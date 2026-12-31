import csv
import json
import os

for _v in ('PROJ_LIB', 'PROJ_DATA', 'GDAL_DATA'):
    os.environ.pop(_v, None)

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import box
from skimage.measure import regionprops

# osgeo e opcional no host Windows (Docker tem GDAL completo).
try:
    from osgeo import gdal
    gdal.UseExceptions()
    gdal.PushErrorHandler('CPLQuietErrorHandler')
except ImportError:
    pass


def _reproject_band(src, band, height, width, transform, crs):
    """Reprojeta uma banda do src para a grade de referencia."""
    from rasterio.warp import Resampling, reproject
    out = np.zeros((height, width), dtype=np.float32)
    reproject(
        source=rasterio.band(src, band),
        destination=out,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=transform,
        dst_crs=crs,
        resampling=Resampling.bilinear,
    )
    nodata = src.nodatavals[band - 1] if src.nodatavals else None
    if nodata is not None and np.isfinite(nodata):
        out[out == nodata] = np.nan
    out[~np.isfinite(out)] = 0.0
    return out


def _load_chm_intensity_on_grid(chm_path, height, width, transform, crs,
                                chm_band=1, intensity_band=2):
    """Le CHM (+ intensidade se existir) alinhados a grade de referencia."""
    with rasterio.open(chm_path) as src:
        chm = _reproject_band(src, chm_band, height, width, transform, crs)
        if src.count >= intensity_band:
            inten = _reproject_band(src, intensity_band, height, width, transform, crs)
        else:
            inten = (chm > 0).astype(np.float32)
            print("   Aviso: raster sem banda de intensidade; cobertura ~= CHM > 0")
    return chm, inten


def _safe_to_file(gdf: gpd.GeoDataFrame, path: str, driver: str = "GPKG") -> None:
    """Grava GeoDataFrame compativel com pandas 3.x (StringDtype) + geopandas/fiona."""
    out = gdf.copy()
    geom_col = out.geometry.name
    for col in out.columns:
        if col == geom_col:
            continue
        dt = out[col].dtype
        if pd.api.types.is_string_dtype(dt) or str(dt).lower().startswith("string"):
            out[col] = out[col].astype(object)
        elif pd.api.types.is_integer_dtype(dt):
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(np.int64)
        elif pd.api.types.is_float_dtype(dt):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
    try:
        out.to_file(path, driver=driver, engine="pyogrio")
        return
    except Exception:
        pass
    props = {}
    for col in out.columns:
        if col == geom_col:
            continue
        dt = out[col].dtype
        if pd.api.types.is_integer_dtype(dt):
            props[col] = "int"
        elif pd.api.types.is_float_dtype(dt):
            props[col] = "float"
        else:
            props[col] = "str"
    geom_types = sorted({g.geom_type for g in out.geometry if g is not None and not g.is_empty})
    geom_type = geom_types[0] if len(geom_types) == 1 else "Unknown"
    out.to_file(path, driver=driver, schema={"geometry": geom_type, "properties": props})


def _metric_gdf(gdf: gpd.GeoDataFrame):
    """Garante geometrias em coordenadas metricas para calculos de area/bloco/distancia."""
    if gdf.crs is not None and not gdf.crs.is_geographic:
        return gdf, False
    # Fallback metrico local (UTM aproximado ou reprojecao para EPSG:31983 / WebMercator)
    try:
        return gdf.to_crs("EPSG:31983"), True
    except Exception:
        return gdf.to_crs("EPSG:3857"), True


def _assign_deterministic_polygon_ids(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Ordena poligonos deterministicamente e atribui `poly_uid` estavel p/ auditoria."""
    gdf = gdf.copy()
    gdf["orig_index"] = list(gdf.index)
    mgdf, _ = _metric_gdf(gdf)
    cent = mgdf.geometry.centroid
    gdf["centroid_x"] = np.round(cent.x.to_numpy(dtype=np.float64), 3)
    gdf["centroid_y"] = np.round(cent.y.to_numpy(dtype=np.float64), 3)
    gdf["area_m2"] = np.round(mgdf.geometry.area.to_numpy(dtype=np.float64), 3)

    gdf = gdf.sort_values(
        by=["DN_mapped", "centroid_x", "centroid_y", "area_m2", "orig_index"],
        kind="mergesort",
    ).reset_index(drop=True)

    gdf["poly_uid"] = [
        f"POLY_{i + 1:04d}_CLS{int(c)}"
        for i, c in enumerate(gdf["DN_mapped"].to_numpy())
    ]
    return gdf


def _spatial_block_stratified_split(
    gdf: gpd.GeoDataFrame,
    train_ratio: float = 0.8,
    block_size_m: float = 512.0,
    merge_touching_m: float = 1.0,
    focal_class: int = 1,
    seed: int = 42,
):
    """
    Divisao 80/20 ESPACIALMENTE INDEPENDENTE por blocos espaciais estratificados.

    1. Associa cada poligono a uma celula de grade espacial de lado `block_size_m`
       (em metros).
    2. Caso dois poligonos se toquem / estejam a menos de `merge_touching_m` na
       fronteira entre dois blocos vizinhos, funde seus grupos espaciais (union-find)
       para que um mesmo macico continuo NUNCA seja partido entre treino e teste.
    3. Aloca grupos espaciais inteiros para `train` ou `test` via otimizacao
       combinatoria deterministica (multi-start + busca local com `seed`), buscando
       preservar a proporcao `train_ratio` por classe (contagem de poligonos e area),
       garantindo >=1 bloco em treino e >=1 em teste para toda classe presente em >=2 grupos.
    """
    if len(gdf) == 0:
        empty = gdf.copy()
        empty["spatial_block_id"] = pd.Series(dtype=str)
        empty["spatial_group_id"] = pd.Series(dtype=str)
        empty["split"] = pd.Series(dtype=str)
        return empty.iloc[0:0].copy(), empty.iloc[0:0].copy(), {}

    mgdf, _ = _metric_gdf(gdf)
    geoms_m = list(mgdf.geometry)
    cent = mgdf.geometry.centroid
    cx = cent.x.to_numpy(dtype=np.float64)
    cy = cent.y.to_numpy(dtype=np.float64)
    areas = np.maximum(mgdf.geometry.area.to_numpy(dtype=np.float64), 1.0)
    classes_arr = gdf["DN_mapped"].to_numpy(dtype=np.int64)

    minx, miny, _, _ = mgdf.total_bounds
    bsize = max(float(block_size_m), 10.0)
    bx = np.floor((cx - minx) / bsize).astype(np.int64)
    by = np.floor((cy - miny) / bsize).astype(np.int64)
    raw_blocks = [f"BLK_{int(ix):03d}_{int(iy):03d}" for ix, iy in zip(bx, by)]

    # Union-Find: poligonos no mesmo bloco OU fisicamente adjacentes (< merge_touching_m)
    n_poly = len(gdf)
    parent = list(range(n_poly))

    def _find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def _union(u: int, v: int) -> None:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    by_block: dict[str, list[int]] = {}
    for idx, bname in enumerate(raw_blocks):
        by_block.setdefault(bname, []).append(idx)
    for idxs in by_block.values():
        first = idxs[0]
        for other in idxs[1:]:
            _union(first, other)

    if merge_touching_m is not None and merge_touching_m >= 0:
        tol = float(merge_touching_m)
        for i in range(n_poly):
            gi = geoms_m[i]
            for j in range(i + 1, n_poly):
                if _find(i) == _find(j):
                    continue
                if gi.distance(geoms_m[j]) <= tol:
                    _union(i, j)

    roots = sorted({_find(i) for i in range(n_poly)})
    root_to_gid = {r: k for k, r in enumerate(roots)}
    poly_gid = np.array([root_to_gid[_find(i)] for i in range(n_poly)], dtype=np.int64)
    group_names = [f"SGRP_{k + 1:03d}" for k in range(len(roots))]

    uniq_cls = sorted(int(c) for c in np.unique(classes_arr))
    cls_to_pos = {c: p for p, c in enumerate(uniq_cls)}
    n_groups = len(roots)
    n_cls = len(uniq_cls)

    g_counts = np.zeros((n_groups, n_cls), dtype=np.float64)
    g_areas = np.zeros((n_groups, n_cls), dtype=np.float64)
    for i in range(n_poly):
        g = poly_gid[i]
        p = cls_to_pos[int(classes_arr[i])]
        g_counts[g, p] += 1.0
        g_areas[g, p] += areas[i]

    tot_counts = g_counts.sum(axis=0)
    tot_areas = g_areas.sum(axis=0)
    cls_n_groups = (g_counts > 0).sum(axis=0)
    test_ratio = float(np.clip(1.0 - float(train_ratio), 0.05, 0.95))

    def _loss(is_test_mask: np.ndarray) -> float:
        if n_groups >= 2 and (is_test_mask.all() or (~is_test_mask).all()):
            return 1e9
        te_c = g_counts[is_test_mask].sum(axis=0)
        te_a = g_areas[is_test_mask].sum(axis=0)
        tr_c = tot_counts - te_c

        cost = 0.0
        for p, c_val in enumerate(uniq_cls):
            w_cls = 3.5 if c_val == focal_class else 1.0
            if cls_n_groups[p] >= 2:
                if te_c[p] < 1 or tr_c[p] < 1:
                    cost += 500.0 * w_cls
            if tot_counts[p] > 0:
                rc = te_c[p] / tot_counts[p]
                cost += w_cls * ((rc - test_ratio) ** 2)
            if tot_areas[p] > 0:
                ra = te_a[p] / tot_areas[p]
                cost += (0.75 * w_cls) * ((ra - test_ratio) ** 2)

        overall_rc = te_c.sum() / max(tot_counts.sum(), 1.0)
        overall_ra = te_a.sum() / max(tot_areas.sum(), 1.0)
        cost += 1.5 * ((overall_rc - test_ratio) ** 2)
        cost += 1.0 * ((overall_ra - test_ratio) ** 2)
        return float(cost)

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n_groups, dtype=bool)
    if n_groups == 1:
        best_mask[0] = False  # 1 unico grupo -> treino
    else:
        best_cost = float("inf")
        n_restarts = 96
        target_g_test = max(1, min(n_groups - 1, int(round(n_groups * test_ratio))))
        for r_idx in range(n_restarts):
            perm = rng.permutation(n_groups)
            cand = np.zeros(n_groups, dtype=bool)
            if r_idx == 0:
                # Inicializacao gulosa ordenada
                for g in perm:
                    cand_try = cand.copy()
                    cand_try[g] = True
                    if _loss(cand_try) < _loss(cand) or cand.sum() == 0:
                        cand = cand_try
            else:
                k_pick = max(1, min(n_groups - 1, target_g_test + int(rng.integers(-2, 3))))
                cand[perm[:k_pick]] = True

            cur_cost = _loss(cand)
            # Busca local (1-flip e 2-swap) ate convergencia
            improved = True
            while improved:
                improved = False
                for g in rng.permutation(n_groups):
                    cand[g] = not cand[g]
                    c_new = _loss(cand)
                    if c_new + 1e-12 < cur_cost:
                        cur_cost = c_new
                        improved = True
                    else:
                        cand[g] = not cand[g]
                if not improved:
                    te_idx = np.flatnonzero(cand)
                    tr_idx = np.flatnonzero(~cand)
                    for g_te in te_idx:
                        for g_tr in tr_idx:
                            cand[g_te] = False
                            cand[g_tr] = True
                            c_new = _loss(cand)
                            if c_new + 1e-12 < cur_cost:
                                cur_cost = c_new
                                improved = True
                                break
                            cand[g_te] = True
                            cand[g_tr] = False
                        if improved:
                            break

            if cur_cost < best_cost:
                best_cost = cur_cost
                best_mask = cand.copy()

    out_gdf = gdf.copy()
    out_gdf["spatial_block_id"] = raw_blocks
    out_gdf["spatial_group_id"] = [group_names[g] for g in poly_gid]
    poly_is_test = np.array([bool(best_mask[g]) for g in poly_gid], dtype=bool)
    out_gdf["split"] = np.where(poly_is_test, "test", "train")

    train_gdf = out_gdf[~poly_is_test].copy()
    test_gdf = out_gdf[poly_is_test].copy()

    # Diagnostico de distancia minima (em metros) entre qualquer poligono de treino e de teste
    min_dist_m = None
    if len(train_gdf) > 0 and len(test_gdf) > 0:
        tr_geoms = [geoms_m[i] for i in range(n_poly) if not poly_is_test[i]]
        te_geoms = [geoms_m[i] for i in range(n_poly) if poly_is_test[i]]
        min_dist_m = float(
            min(g_tr.distance(g_te) for g_tr in tr_geoms for g_te in te_geoms)
        )

    shared_groups = sorted(
        set(train_gdf["spatial_group_id"]) & set(test_gdf["spatial_group_id"])
    )
    assert len(shared_groups) == 0, f"Vazamento de grupo espacial detectado: {shared_groups}"

    split_meta = {
        "split_mode": "spatial_block",
        "block_size_m": float(bsize),
        "merge_touching_m": float(merge_touching_m),
        "train_ratio_target": float(train_ratio),
        "seed": int(seed),
        "n_polygons_total": int(n_poly),
        "n_polygons_train": int(len(train_gdf)),
        "n_polygons_test": int(len(test_gdf)),
        "n_spatial_groups_total": int(n_groups),
        "n_spatial_groups_train": int((~best_mask).sum()),
        "n_spatial_groups_test": int(best_mask.sum()),
        "shared_spatial_groups": 0,
        "min_train_test_polygon_distance_m": (
            round(min_dist_m, 3) if min_dist_m is not None else None
        ),
        "grid_origin_metric": {"minx": float(minx), "miny": float(miny)},
    }
    return train_gdf, test_gdf, split_meta


def _random_stratified_split(gdf: gpd.GeoDataFrame, train_ratio: float = 0.8, seed: int = 42):
    """Fallback legado: divisao aleatoria estratificada por classe."""
    out_gdf = gdf.copy()
    out_gdf["spatial_block_id"] = "NONE_RANDOM"
    out_gdf["spatial_group_id"] = [f"POLYGRP_{i + 1:04d}" for i in range(len(out_gdf))]
    train_parts = []
    for _, grp in out_gdf.groupby("DN_mapped", group_keys=False):
        n = max(1, int(round(len(grp) * train_ratio))) if len(grp) > 1 else len(grp)
        n = min(n, len(grp))
        train_parts.append(grp.sample(n=n, random_state=seed))
    train_gdf = (
        gpd.GeoDataFrame(pd.concat(train_parts, axis=0), crs=out_gdf.crs)
        if train_parts else out_gdf.iloc[0:0].copy()
    )
    test_gdf = out_gdf.drop(index=train_gdf.index).copy()
    train_gdf["split"] = "train"
    test_gdf["split"] = "test"
    split_meta = {
        "split_mode": "random",
        "block_size_m": None,
        "merge_touching_m": None,
        "train_ratio_target": float(train_ratio),
        "seed": int(seed),
        "n_polygons_total": int(len(out_gdf)),
        "n_polygons_train": int(len(train_gdf)),
        "n_polygons_test": int(len(test_gdf)),
        "n_spatial_groups_total": int(len(out_gdf)),
        "n_spatial_groups_train": int(len(train_gdf)),
        "n_spatial_groups_test": int(len(test_gdf)),
        "shared_spatial_groups": 0,
        "min_train_test_polygon_distance_m": None,
    }
    return train_gdf, test_gdf, split_meta


def _save_split_audit_artifacts(
    out_base_dir: str,
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    split_meta: dict,
    mapping: dict,
):
    """Salva lista/IDs explicitos dos poligonos de treino e teste (JSON, CSV e GPKG de blocos)."""
    combined = pd.concat([train_gdf, test_gdf], axis=0).sort_values("poly_uid")
    per_class = {}
    for cls_id in sorted(int(c) for c in combined["DN_mapped"].unique()):
        sub_tr = train_gdf[train_gdf["DN_mapped"] == cls_id]
        sub_te = test_gdf[test_gdf["DN_mapped"] == cls_id]
        n_tot = len(sub_tr) + len(sub_te)
        a_tr = float(sub_tr["area_m2"].sum()) if len(sub_tr) else 0.0
        a_te = float(sub_te["area_m2"].sum()) if len(sub_te) else 0.0
        a_tot = a_tr + a_te
        per_class[str(cls_id)] = {
            "n_train": int(len(sub_tr)),
            "n_test": int(len(sub_te)),
            "n_total": int(n_tot),
            "test_poly_fraction": round(len(sub_te) / max(n_tot, 1), 4),
            "area_train_ha": round(a_tr / 1e4, 4),
            "area_test_ha": round(a_te / 1e4, 4),
            "test_area_fraction": round(a_te / max(a_tot, 1e-9), 4),
        }

    records = []
    for _, row in combined.iterrows():
        records.append({
            "poly_uid": str(row["poly_uid"]),
            "split": str(row["split"]),
            "DN_original": int(row["DN"]),
            "DN_mapped": int(row["DN_mapped"]),
            "spatial_block_id": str(row["spatial_block_id"]),
            "spatial_group_id": str(row["spatial_group_id"]),
            "area_m2": round(float(row["area_m2"]), 3),
            "centroid_x": round(float(row["centroid_x"]), 3),
            "centroid_y": round(float(row["centroid_y"]), 3),
            "orig_index": int(row["orig_index"]),
        })

    audit = {
        **split_meta,
        "dn_to_class_mapping": {str(k): int(v) for k, v in mapping.items()},
        "per_class_summary": per_class,
        "train_polygon_ids": sorted(train_gdf["poly_uid"].astype(str).tolist()),
        "test_polygon_ids": sorted(test_gdf["poly_uid"].astype(str).tolist()),
        "polygons": records,
    }

    json_path = os.path.join(out_base_dir, "polygon_splits.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(out_base_dir, "polygon_splits.csv")
    if records:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    # Salva tambem os retangulos dos blocos espaciais ocupados para auditoria no QGIS
    if split_meta.get("split_mode") == "spatial_block" and split_meta.get("grid_origin_metric"):
        bsize = float(split_meta["block_size_m"])
        ox = float(split_meta["grid_origin_metric"]["minx"])
        oy = float(split_meta["grid_origin_metric"]["miny"])
        mgdf, _ = _metric_gdf(combined)
        block_rows = []
        for (bid, gid, sp), grp in combined.groupby(
            ["spatial_block_id", "spatial_group_id", "split"]
        ):
            parts = bid.split("_")
            if len(parts) == 3:
                ix, iy = int(parts[1]), int(parts[2])
                geom = box(ox + ix * bsize, oy + iy * bsize,
                           ox + (ix + 1) * bsize, oy + (iy + 1) * bsize)
                block_rows.append({
                    "spatial_block_id": bid,
                    "spatial_group_id": gid,
                    "split": sp,
                    "n_polygons": int(len(grp)),
                    "area_polygons_ha": round(float(grp["area_m2"].sum()) / 1e4, 4),
                    "geometry": geom,
                })
        if block_rows:
            bgdf = gpd.GeoDataFrame(block_rows, crs=mgdf.crs)
            if combined.crs is not None and bgdf.crs != combined.crs:
                bgdf = bgdf.to_crs(combined.crs)
            blocks_gpkg = os.path.join(out_base_dir, "spatial_blocks_split.gpkg")
            _safe_to_file(bgdf, blocks_gpkg, driver="GPKG")
            print(f"   Blocos espaciais salvos p/ auditoria GIS: {blocks_gpkg}")

    print(f"   Auditoria de poligonos (treino/teste) salva em: {json_path} e {csv_path}")


def process_itc_rasterization(
    img_path,
    shp_path,
    out_base_dir,
    train_ratio=0.8,
    apply_gaussian=True,
    gaussian_sigma=2,
    calc_distance=True,
    seed=42,
    classes_dist_map=None,
    dist_map_as_cluster=True,
    cluster_edge_m=10.0,
    chm_path=None,
    chm_band=1,
    intensity_band=2,
    chm_min_m=4.0,
    chm_filter_class=1,
    remap_dense=False,
    num_classes: int | None = None,
    split_mode: str = "spatial_block",
    spatial_block_m: float = 512.0,
    merge_touching_m: float = 1.0,
    reg_outer_anchor_m: float = 1.0,
):
    """
    Rasteriza poligonos rotulados em conjuntos de treino e teste (holdout) com:
      - Divisao espacialmente independente por blocos (`split_mode='spatial_block'`),
        evitando vazamento espacial entre treino e teste.
      - Identificadores deterministicos (`poly_uid`) salvos em `polygon_splits.{json,csv}`.
      - Mapa de pertinencia suave ao macico (`ITCs_distance_{train,test}.tif`) com rampa
        linear simetrica de `cluster_edge_m` (ex.: 10 m = +-5 m) centrada na borda.
      - Mascara explicita de validade da regressao L1 (`ITCs_reg_mask_{train,test}.tif`)
        incluindo integralmente a faixa simetrica de transicao (+5 m internos + 5 m
        externos + ancora externa em 0) e os poligonos explicitos de classes negativas.
    """
    print("1. Lendo a imagem de referência...")
    with rasterio.open(img_path) as src:
        meta = src.meta.copy()
        transform = src.transform
        width = src.width
        height = src.height
        crs = src.crs

    meta.update({
        "driver": "GTiff",
        "compress": "DEFLATE",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    })

    print("2. Lendo e preparando o vetor de anotações...")
    gdf = gpd.read_file(shp_path)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()

    if gdf.crs != crs:
        print(f"   Reprojetando anotações para {crs}...")
        gdf = gdf.to_crs(crs)

    print("   Calculando mapeamento de classes...")
    if 'DN' not in gdf.columns:
        raise SystemExit("[ABORT] annotations sem coluna 'DN' (classe).")
    dn_num = pd.to_numeric(gdf['DN'], errors='coerce')
    valid_dn = np.isfinite(dn_num.to_numpy(dtype=np.float64))
    valid_geom = gdf.geometry.notna() & (~gdf.geometry.is_empty)
    keep_rows = valid_dn & valid_geom.to_numpy(dtype=bool)
    n_dropped = int((~keep_rows).sum())
    if n_dropped > 0:
        print(f"   [WARN] Ignorando {n_dropped} feicao(oes) com DN nulo/invalido ou geometria vazia.")
        gdf = gdf.loc[keep_rows].copy()
        dn_num = dn_num.loc[keep_rows]
    if len(gdf) == 0:
        raise SystemExit("[ABORT] Nenhuma anotacao valida com DN numerico encontrada no AOI.")
    gdf['DN'] = dn_num.astype(int)
    unique_dns = sorted(int(v) for v in gdf['DN'].unique())
    if num_classes is not None and not remap_dense:
        ncls = int(num_classes)
        bad = [d for d in unique_dns if d < 1 or d >= ncls]
        if bad:
            raise SystemExit(
                f"[ABORT] annotations tem DN {bad} incompatível com "
                f"num_classes={ncls} (válidos: 1..{ncls - 1}).\n"
                f"        DNs nesta AOI: {unique_dns}\n"
                f"        Corrija o GPKG (ex. 9→5) e rode com -forceResolve."
            )

    if remap_dense:
        mapping = {val: i + 1 for i, val in enumerate(unique_dns)}
        print(f"   [WARN] remap_dense=True: {unique_dns} -> {[mapping[v] for v in unique_dns]}")
    else:
        mapping = {val: val for val in unique_dns}
        print(f"   identidade DN->raster: {unique_dns}")

    if classes_dist_map is not None:
        classes_dist_map = sorted({int(c) for c in classes_dist_map})
        ausentes = [c for c in classes_dist_map if c not in mapping.values()]
        if ausentes:
            print(f"   [WARN] classes_dist_map: {ausentes} sem polígonos — ignoradas.")
        if not set(classes_dist_map) & set(mapping.values()):
            raise ValueError(
                f"classes_dist_map={classes_dist_map} não contém nenhuma das "
                f"classes existentes {sorted(mapping.values())}."
            )

    gdf['DN_mapped'] = gdf['DN'].astype(int).map(mapping)
    gdf = _assign_deterministic_polygon_ids(gdf)

    os.makedirs(out_base_dir, exist_ok=True)
    out_txt_path = os.path.join(out_base_dir, "ITCs_classes_report.txt")
    with open(out_txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Mode: {'dense_remap' if remap_dense else 'identity'}\n")
        f.write(f"Split_Mode: {split_mode} (block_m={spatial_block_m}, seed={seed})\n")
        f.write("Original_DN -> Mapped_Class\n")
        for orig, mapped in mapping.items():
            f.write(f"{orig} -> {mapped}\n")
        if calc_distance:
            f.write(
                f"Classes no mapa de distancia: "
                f"{classes_dist_map if classes_dist_map is not None else 'todas'}\n"
            )
            f.write(
                "Modo do mapa de distancia: "
                + (
                    f"macico (pertinencia 1 dentro / 0 fora, rampa simetrica "
                    f"+-{cluster_edge_m / 2:g} m, mascara L1 simetrica com ancora +{reg_outer_anchor_m:g} m)"
                    if dist_map_as_cluster else "copa (cone normalizado por poligono)"
                )
                + "\n"
            )

    focal_cls = classes_dist_map[0] if classes_dist_map else int(chm_filter_class)
    split_mode_clean = (split_mode or "spatial_block").strip().lower()
    print(
        f"\n3. Dividindo polígonos ({train_ratio * 100:.0f}% Treino / "
        f"{(1 - train_ratio) * 100:.0f}% Teste) | modo={split_mode_clean}..."
    )
    if split_mode_clean == "spatial_block":
        train_gdf, test_gdf, split_meta = _spatial_block_stratified_split(
            gdf,
            train_ratio=train_ratio,
            block_size_m=spatial_block_m,
            merge_touching_m=merge_touching_m,
            focal_class=focal_cls,
            seed=seed,
        )
    elif split_mode_clean == "random":
        train_gdf, test_gdf, split_meta = _random_stratified_split(
            gdf, train_ratio=train_ratio, seed=seed
        )
    else:
        raise ValueError(f"--split_mode inválido: {split_mode} (use 'spatial_block' ou 'random').")

    print(f"   Total de polígonos: {len(gdf)}")
    print(
        f"   TREINO: {len(train_gdf)} polígonos "
        f"({split_meta.get('n_spatial_groups_train')} grupos espaciais)"
    )
    print(
        f"   TESTE : {len(test_gdf)} polígonos "
        f"({split_meta.get('n_spatial_groups_test')} grupos espaciais)"
    )
    if split_meta.get("min_train_test_polygon_distance_m") is not None:
        print(
            f"   Distância mínima entre polígonos treino vs. teste: "
            f"{split_meta['min_train_test_polygon_distance_m']:.2f} m"
        )

    _save_split_audit_artifacts(out_base_dir, train_gdf, test_gdf, split_meta, mapping)

    splits = {
        'train': {
            'gdf': train_gdf,
            'other_gdf': test_gdf,
            'label_path': os.path.join(out_base_dir, "ITCs_labels_train.tif"),
            'dist_path': os.path.join(out_base_dir, "ITCs_distance_train.tif"),
            'reg_mask_path': os.path.join(out_base_dir, "ITCs_reg_mask_train.tif"),
            'vector_path': os.path.join(out_base_dir, "ITCs_crowns_train.gpkg"),
        },
        'test': {
            'gdf': test_gdf,
            'other_gdf': train_gdf,
            'label_path': os.path.join(out_base_dir, "ITCs_labels_test.tif"),
            'dist_path': os.path.join(out_base_dir, "ITCs_distance_test.tif"),
            'reg_mask_path': os.path.join(out_base_dir, "ITCs_reg_mask_test.tif"),
            'vector_path': os.path.join(out_base_dir, "ITCs_crowns_test.gpkg"),
        },
    }

    chm = None
    inten = None
    lidar_cov = None
    if chm_path:
        print(
            f"\n2b. Lendo CHM + banda {intensity_band} (cobertura LiDAR) para filtrar classe {chm_filter_class} "
            f"(so onde ha LiDAR: B{intensity_band}>0 e CHM<={chm_min_m} -> classe 0)..."
        )
        chm, inten = _load_chm_intensity_on_grid(
            chm_path, height, width, transform, crs,
            chm_band=chm_band, intensity_band=intensity_band,
        )
        lidar_cov = inten > 0
        print(f"   CHM: min={float(np.nanmin(chm)):.2f} max={float(np.nanmax(chm)):.2f} m")
        print(f"   cobertura LiDAR (B{intensity_band}>0): {100.0 * float(lidar_cov.mean()):.2f}% da cena")

    for split_name, split_data in splits.items():
        print(f"\nProcessando conjunto de {split_name.upper()}...")
        current_gdf = split_data['gdf'].copy()
        other_gdf = split_data['other_gdf']

        if len(current_gdf):
            shapes_classes = (
                (geom, int(val))
                for geom, val in zip(current_gdf.geometry, current_gdf['DN_mapped'])
            )
            labeled_array = rasterize(
                shapes=shapes_classes,
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=rasterio.int32,
            )
        else:
            labeled_array = np.zeros((height, width), dtype=np.int32)

        # Mascara de pixels do OUTRO split (garante zero vazamento na faixa externa de 5 m)
        if len(other_gdf):
            other_occupied = rasterize(
                shapes=((geom, 1) for geom in other_gdf.geometry),
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=rasterio.uint8,
            ) > 0
            # Garante disjuncao estrita em nivel de pixel no holdout
            if split_name == "test":
                overlap_px = int(((labeled_array > 0) & other_occupied).sum())
                if overlap_px > 0:
                    print(
                        f"   [audit] {overlap_px} px de borda compartilhados com treino "
                        f"removidos de ITCs_labels_test.tif"
                    )
                    labeled_array[other_occupied] = 0
        else:
            other_occupied = np.zeros((height, width), dtype=bool)

        low_with_lidar = np.zeros((height, width), dtype=bool)
        if chm is not None and lidar_cov is not None:
            cls = int(chm_filter_class)
            in_cls = labeled_array == cls
            low_with_lidar = in_cls & lidar_cov & (chm <= float(chm_min_m))
            keep_no_lidar = in_cls & ~lidar_cov
            n_low = int(low_with_lidar.sum())
            n_keep_gap = int(keep_no_lidar.sum())
            labeled_array[low_with_lidar] = 0
            print(f"   COM LiDAR e CHM <= {chm_min_m} m: {n_low:,} px -> classe 0")
            print(f"   SEM LiDAR (gap): {n_keep_gap:,} px mantidos como classe {cls}")

        meta_label = meta.copy()
        meta_label.update({'count': 1, 'dtype': rasterio.uint8, 'nodata': 0})
        with rasterio.open(split_data['label_path'], 'w', **meta_label) as dst:
            dst.write(labeled_array.astype(np.uint8), 1)
        print(f"   Imagem rotulada salva: {split_data['label_path']}")

        current_gdf['instance_id'] = range(1, len(current_gdf) + 1)
        gpkg_cols = [
            'poly_uid', 'split', 'spatial_block_id', 'spatial_group_id',
            'DN', 'DN_mapped', 'instance_id', 'area_m2', 'centroid_x',
            'centroid_y', 'orig_index', 'geometry',
        ]
        gpkg_cols = [c for c in gpkg_cols if c in current_gdf.columns or c == 'geometry']
        _safe_to_file(current_gdf[gpkg_cols], split_data['vector_path'], driver='GPKG')
        print(f"   Vetor do split salvo: {split_data['vector_path']} ({len(current_gdf)} polígonos)")

        if calc_distance:
            dist_gdf = current_gdf
            if classes_dist_map is not None:
                dist_gdf = current_gdf[current_gdf['DN_mapped'].isin(classes_dist_map)]
                print(
                    f"   Mapa de distância só com as classes {classes_dist_map}: "
                    f"{len(dist_gdf)} de {len(current_gdf)} polígonos."
                )
            if len(dist_gdf):
                shapes_instances = (
                    (geom, int(val))
                    for geom, val in zip(dist_gdf.geometry, dist_gdf['instance_id'])
                )
                instance_array = rasterize(
                    shapes=shapes_instances,
                    out_shape=(height, width),
                    transform=transform,
                    fill=0,
                    dtype=rasterio.int32,
                )
            else:
                instance_array = np.zeros((height, width), dtype=np.int32)

            if chm is not None and int(chm_filter_class) in (
                set(classes_dist_map) if classes_dist_map is not None
                else set(np.unique(labeled_array).tolist())
            ):
                drop = (instance_array > 0) & (labeled_array != int(chm_filter_class))
                instance_array[drop] = 0

            inside = instance_array > 0
            explicit_neg = (labeled_array > 0) & (~inside)

            if dist_map_as_cluster:
                px_x, px_y = abs(transform.a), abs(transform.e)
                if crs is not None and crs.is_geographic:
                    lat_c = np.deg2rad(transform.f + transform.e * height / 2)
                    px_x, px_y = px_x * 111320 * np.cos(lat_c), px_y * 111320
                px_m = 0.5 * (px_x + px_y)

                if inside.any() and cluster_edge_m > 0:
                    half_band_m = float(cluster_edge_m) / 2.0
                    print(
                        f"   Rampa simétrica centrada na borda: +-{half_band_m:g} m "
                        f"(largura total {cluster_edge_m:g} m, 0.5 na borda)..."
                    )
                    d_in = distance_transform_edt(inside, sampling=(px_y, px_x)).astype(np.float32)
                    d_out = distance_transform_edt(~inside, sampling=(px_y, px_x)).astype(np.float32)
                    s = np.where(inside, d_in, -d_out).astype(np.float32)
                    del d_in
                    dist_array = np.clip(0.5 + s / float(cluster_edge_m), 0.0, 1.0).astype(np.float32)
                    # Mascara SIMETRICA para perda L1: interior completo + 5 m internos
                    # + 5 m externos + faixa-ancora externa em 0.0 (p/ ancorar o fim da rampa)
                    gauss_tail_m = (2.0 * float(gaussian_sigma) * px_m) if apply_gaussian else 0.0
                    outer_reach_m = half_band_m + max(float(reg_outer_anchor_m), gauss_tail_m)
                    in_outer_transition = (~inside) & (d_out <= outer_reach_m)
                    del d_out, s
                else:
                    dist_array = inside.astype(np.float32)
                    in_outer_transition = np.zeros_like(inside, dtype=bool)

                if apply_gaussian and inside.any():
                    dist_array = gaussian_filter(dist_array, sigma=gaussian_sigma).astype(np.float32)
                    dist_array = np.clip(dist_array, 0.0, 1.0)

                if classes_dist_map is not None:
                    dist_array[explicit_neg] = 0.0

                # Mascara final de validade para a perda L1 da regressao:
                #   1) interior dos macicos alvo (inclui os 5 m internos da rampa);
                #   2) faixa externa completa de 5 m (+ ancora externa em 0.0);
                #   3) poligonos explicitos de classes negativas (alvo = 0.0);
                # Exclui: gaps internos filtrados por CHM<=4m e poligonos do outro split.
                reg_valid_mask = (inside | in_outer_transition | explicit_neg)
                reg_valid_mask &= (~low_with_lidar)
                reg_valid_mask &= (~other_occupied)
                dist_array[other_occupied] = 0.0

                print(
                    f"   Máscara L1 simétrica: interior={int(inside.sum()):,} px | "
                    f"transição externa ({cluster_edge_m/2:g}m + âncora)={int((in_outer_transition & ~low_with_lidar & ~other_occupied).sum()):,} px | "
                    f"negativos explícitos={int(explicit_neg.sum()):,} px | "
                    f"total válido={int(reg_valid_mask.sum()):,} px"
                )
            else:
                global_dist = distance_transform_edt(inside)
                if apply_gaussian:
                    global_dist = gaussian_filter(global_dist, sigma=gaussian_sigma)
                dist_array = np.zeros_like(global_dist, dtype=np.float32)
                for prop in regionprops(instance_array):
                    mask = prop.image
                    min_row, min_col, max_row, max_col = prop.bbox
                    obj_dist = global_dist[min_row:max_row, min_col:max_col].copy()
                    obj_values = obj_dist[mask]
                    min_val, max_val = obj_values.min(), obj_values.max()
                    if max_val > min_val:
                        obj_dist[mask] = (obj_values - min_val) / (max_val - min_val)
                    else:
                        obj_dist[mask] = 0.0
                    dist_array[min_row:max_row, min_col:max_col][mask] = obj_dist[mask]
                reg_valid_mask = (inside | explicit_neg) & (~low_with_lidar) & (~other_occupied)

            meta_dist = meta.copy()
            meta_dist.update({'count': 1, 'dtype': rasterio.float32, 'nodata': 0})
            with rasterio.open(split_data['dist_path'], 'w', **meta_dist) as dst:
                dst.write(dist_array.astype(np.float32), 1)
            print(f"   Imagem de distância salva: {split_data['dist_path']}")

            meta_rmask = meta.copy()
            meta_rmask.update({'count': 1, 'dtype': rasterio.uint8, 'nodata': 0})
            with rasterio.open(split_data['reg_mask_path'], 'w', **meta_rmask) as dst:
                dst.write(reg_valid_mask.astype(np.uint8), 1)
            print(f"   Máscara simétrica L1 salva: {split_data['reg_mask_path']}")
        else:
            print("   Cálculo do mapa de distância ignorado (calc_distance=False).")

    print("\nPipeline de divisão espacial e rasterização concluído com sucesso!")


def _as_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ('1', 'true', 't', 'yes', 'y', 'sim', 's')


def _lista_classes(valores):
    import re
    nums = re.findall(r'-?\d+', ' '.join(valores))
    if not nums:
        raise SystemExit(f"--classes_dist_map: nenhuma classe reconhecida em {valores}")
    return [int(n) for n in nums]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="Divide polígonos espacialmente em treino/teste e rasteriza rótulos, "
                    "mapas de pertinência suave e máscara simétrica L1."
    )
    p.add_argument('--img_path', default="", help='Imagem de referência (grade de saída).')
    p.add_argument('--shp_path', default="", help='Polígonos rotulados (campo DN = classe).')
    p.add_argument('--out_base_dir', default="")
    p.add_argument('--train_ratio', type=float, default=0.8)
    p.add_argument('--split_mode', type=str, default='spatial_block',
                   choices=['spatial_block', 'random'],
                   help="Modo da divisão 80/20 treino/teste: 'spatial_block' (padrão, "
                        "blocos espaciais estratificados) ou 'random' (legado).")
    p.add_argument('--spatial_block_m', type=float, default=512.0,
                   help='Lado (m) dos blocos espaciais para independência treino/teste.')
    p.add_argument('--merge_touching_m', type=float, default=1.0,
                   help='Funde polígonos a menos desta distância (m) no mesmo grupo espacial.')
    p.add_argument('--reg_outer_anchor_m', type=float, default=1.0,
                   help='Faixa externa extra (m) além dos 5 m externos p/ ancorar alvo 0 na L1.')
    p.add_argument('--apply_gaussian', type=_as_bool, default=True)
    p.add_argument('--gaussian_sigma', type=float, default=2)
    p.add_argument('--calc_distance', type=_as_bool, default=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--classes_dist_map', nargs='+', default=['1'])
    p.add_argument('--remap_dense', type=_as_bool, default=False)
    p.add_argument('--dist_map_as_cluster', type=_as_bool, default=True)
    p.add_argument('--cluster_edge_m', type=float, default=10.0)
    p.add_argument('--chm_path', default="")
    p.add_argument('--chm_band', type=int, default=1)
    p.add_argument('--intensity_band', type=int, default=2)
    p.add_argument('--chm_min_m', type=float, default=4.0)
    p.add_argument('--chm_filter_class', type=int, default=1)
    p.add_argument('--num_classes', type=int, default=None)
    a = p.parse_args()

    process_itc_rasterization(
        img_path=a.img_path,
        shp_path=a.shp_path,
        out_base_dir=a.out_base_dir,
        train_ratio=a.train_ratio,
        apply_gaussian=a.apply_gaussian,
        gaussian_sigma=a.gaussian_sigma,
        calc_distance=a.calc_distance,
        seed=a.seed,
        classes_dist_map=(_lista_classes(a.classes_dist_map)
                          if a.classes_dist_map is not None else None),
        dist_map_as_cluster=a.dist_map_as_cluster,
        cluster_edge_m=a.cluster_edge_m,
        chm_path=(a.chm_path or None),
        chm_band=a.chm_band,
        intensity_band=a.intensity_band,
        chm_min_m=a.chm_min_m,
        chm_filter_class=a.chm_filter_class,
        remap_dense=a.remap_dense,
        num_classes=a.num_classes,
        split_mode=a.split_mode,
        spatial_block_m=a.spatial_block_m,
        merge_touching_m=a.merge_touching_m,
        reg_outer_anchor_m=a.reg_outer_anchor_m,
    )
