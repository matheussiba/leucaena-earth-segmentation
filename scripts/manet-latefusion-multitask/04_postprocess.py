# -*- coding: utf-8 -*-
"""
04_postprocess.py
=================
Pós-processamento e vetorização da saída da Regression Head (`pred_dist.tif`):

  1. Filtro Gaussiano com sigma e janela ajustáveis (px);
  2. Binarização pelo limiar escolhido (`filtrado >= threshold` -> 1);
  3. Rotulação de componentes conexos e remoção de objetos < `--min_size` px;
  4. Gravação tanto do raster binário parametrizado (`<nome>_bin_t<thr>_min<min>.tif`)
     quanto do nome canônico inequívoco `pred_reg_post_mask.tif`;
  5. Vetorização georreferenciada dos maciços filtrados em `pred_reg_post_polygons.gpkg`
     (e opcionalmente `.geojson`) + metadados auditáveis `postprocess_metadata.json`.
"""
import argparse
import json
import os
import time

for _v in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_v, None)

import numpy as np
import rasterio
from rasterio.features import shapes as rio_shapes
from scipy.ndimage import gaussian_filter
from skimage.measure import label, regionprops

ENTRADA = "pred_dist.tif"


def area_pixel_m2(src):
    """Área de um pixel em m² (aproximada na latitude central se o CRS for geográfico)."""
    px, py = abs(src.transform.a), abs(src.transform.e)
    if src.crs is not None and src.crs.is_geographic:
        lat = np.deg2rad(src.bounds.bottom + (src.bounds.top - src.bounds.bottom) / 2)
        return px * 111320 * np.cos(lat) * py * 110574
    return px * py


def _fmt(v):
    return f"{v:g}"


def _vectorize_binary_mask(mask_u8: np.ndarray, transform, crs, connectivity: int,
                           out_gpkg: str, out_geojson: str | None = None) -> dict:
    """Vetoriza máscara binária (valor 1) preservando exatamente a geometria de pixels."""
    import geopandas as gpd
    from shapely.geometry import shape

    conn = 8 if int(connectivity) == 2 else 4
    feats = []
    if int((mask_u8 == 1).sum()) > 0:
        for idx, (geom_dict, val) in enumerate(
            rio_shapes(mask_u8, mask=(mask_u8 == 1), connectivity=conn, transform=transform),
            start=1,
        ):
            if int(val) != 1:
                continue
            geom = shape(geom_dict)
            if geom.is_empty:
                continue
            feats.append({"stand_id": idx, "class_id": 1, "geometry": geom})

    if feats:
        gdf = gpd.GeoDataFrame(feats, crs=crs)
        if crs is not None and getattr(crs, "is_geographic", False):
            try:
                areas_m2 = gdf.to_crs("EPSG:31983").geometry.area.to_numpy(dtype=np.float64)
            except Exception:
                areas_m2 = gdf.to_crs("EPSG:3857").geometry.area.to_numpy(dtype=np.float64)
        else:
            areas_m2 = gdf.geometry.area.to_numpy(dtype=np.float64)
        gdf["area_m2"] = np.round(areas_m2, 3)
        gdf["area_ha"] = np.round(areas_m2 / 1e4, 6)
        total_ha = float(areas_m2.sum() / 1e4)
    else:
        from shapely.geometry import Polygon
        gdf = gpd.GeoDataFrame(
            {"stand_id": [], "class_id": [], "area_m2": [], "area_ha": []},
            geometry=[Polygon()][0:0],
            crs=crs,
        )
        total_ha = 0.0

    def _write_vec(df, path, drv):
        try:
            df.to_file(path, driver=drv, engine="pyogrio")
            return
        except Exception:
            pass
        props = {c: ("int" if str(df[c].dtype).startswith("int") else "float")
                 for c in df.columns if c != df.geometry.name}
        df.to_file(path, driver=drv, schema={"geometry": "Polygon", "properties": props})

    _write_vec(gdf, out_gpkg, "GPKG")
    if out_geojson:
        _write_vec(gdf, out_geojson, "GeoJSON")
    return {
        "n_polygons": int(len(gdf)),
        "total_area_ha": round(total_ha, 4),
        "gpkg": out_gpkg,
        "geojson": out_geojson,
    }


def main():
    p = argparse.ArgumentParser(
        description="Filtro Gaussiano + limiar + remoção de objetos pequenos + "
                    "vetorização sobre o mapa contínuo da Regression Head."
    )
    p.add_argument("--input", default=ENTRADA, help="Mapa contínuo pred_dist.tif (1 banda).")
    p.add_argument("--out_dir", default=None, help="Pasta de saída (default: pasta do --input).")
    p.add_argument("--sigma", type=float, default=2.0, help="Sigma do filtro Gaussiano (px).")
    p.add_argument("--window", type=int, default=None, help="Janela ímpar do filtro (px).")
    p.add_argument("--threshold", type=float, default=0.5, help="Limiar sobre o mapa filtrado.")
    p.add_argument("--min_size", type=int, default=500,
                   help="Objetos com MENOS que este nº de pixels são removidos.")
    p.add_argument("--connectivity", type=int, default=2, choices=[1, 2],
                   help="Vizinhança: 1 = 4-vizinhos, 2 = 8-vizinhos (padrão).")
    p.add_argument("--save_filtered",
                   type=lambda v: str(v).lower() in ("1", "true", "t", "sim", "s", "yes"),
                   default=True)
    p.add_argument("--vectorize",
                   type=lambda v: str(v).lower() in ("1", "true", "t", "sim", "s", "yes"),
                   default=True,
                   help="Gera polígonos vetorizados pred_reg_post_polygons.gpkg (padrão: True).")
    p.add_argument("--save_geojson",
                   type=lambda v: str(v).lower() in ("1", "true", "t", "sim", "s", "yes"),
                   default=False,
                   help="Salva também cópia em GeoJSON além do GPKG.")
    a = p.parse_args()

    if a.sigma < 0:
        raise SystemExit("--sigma deve ser >= 0.")
    if a.window is not None:
        if a.window < 1:
            raise SystemExit("--window deve ser >= 1.")
        if a.window % 2 == 0:
            a.window += 1

    out_dir = a.out_dir or os.path.dirname(os.path.abspath(a.input))
    os.makedirs(out_dir, exist_ok=True)
    nome = os.path.splitext(os.path.basename(a.input))[0]
    t0 = time.time()

    with rasterio.open(a.input) as src:
        perfil = src.profile.copy()
        transform = src.transform
        crs = src.crs
        dist = src.read(1).astype(np.float32, copy=False)
        a_px = area_pixel_m2(src)

    nan = ~np.isfinite(dist)
    dist[nan] = 0.0
    print(f"Entrada (Regression Head): {a.input}")
    print(f"  {dist.shape[1]} x {dist.shape[0]} px | pixel ≈ {a_px:.4f} m² | "
          f"NaN: {100 * nan.mean():.2f}%")

    if a.sigma > 0:
        raio = a.window // 2 if a.window is not None else int(np.ceil(4 * a.sigma))
        janela = 2 * raio + 1
        print(f"Filtro Gaussiano: sigma = {_fmt(a.sigma)} px | janela = {janela} x {janela} px")
        filt = gaussian_filter(dist, sigma=a.sigma, radius=raio, mode="nearest")
    else:
        janela = 1
        filt = dist
    del dist

    caminho_f = None
    if a.save_filtered:
        caminho_f = os.path.join(out_dir, f"{nome}_gauss_s{_fmt(a.sigma)}_w{janela}.tif")
        pf = perfil.copy()
        pf.update(dtype="float32", count=1, nodata=np.nan, compress="deflate",
                  tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        saida = filt.copy()
        saida[nan] = np.nan
        with rasterio.open(caminho_f, "w", **pf) as dst:
            dst.write(saida, 1)
        del saida
        print(f"  salvo: {caminho_f}")

    binario = filt >= a.threshold
    binario[nan] = False
    del filt

    rot = label(binario, connectivity=a.connectivity)
    props = regionprops(rot)
    manter = np.zeros(rot.max() + 1, dtype=bool)
    areas = np.array([r.area for r in props], dtype=np.int64) if props else np.zeros(0, dtype=np.int64)
    rotulos = np.array([r.label for r in props], dtype=np.int64) if props else np.zeros(0, dtype=np.int64)
    grandes = areas >= a.min_size
    if grandes.any():
        manter[rotulos[grandes]] = True
    final_u8 = manter[rot].astype(np.uint8)
    del rot

    n_rem = int((~grandes).sum()) if areas.size else 0
    px_rem = int(areas[~grandes].sum()) if areas.size else 0
    n_kept = int(grandes.sum()) if areas.size else 0
    print(f"Objetos ({'8' if a.connectivity == 2 else '4'}-vizinhos): {len(props):,} | "
          f"removidos (< {a.min_size} px): {n_rem:,} ({px_rem:,} px) | mantidos: {n_kept:,}")

    caminho_b = os.path.join(out_dir, f"{nome}_bin_t{_fmt(a.threshold)}_min{a.min_size}.tif")
    caminho_canon = os.path.join(out_dir, "pred_reg_post_mask.tif")
    pb = perfil.copy()
    pb.update(dtype="uint8", count=1, nodata=None, compress="deflate",
              tiled=True, blockxsize=512, blockysize=512)
    for out_p in {caminho_b, caminho_canon}:
        with rasterio.open(out_p, "w", **pb) as dst:
            dst.write(final_u8, 1)
        print(f"  salvo (máscara binária Regression Head): {out_p}")

    vec_info = None
    if a.vectorize:
        out_gpkg = os.path.join(out_dir, "pred_reg_post_polygons.gpkg")
        out_geojson = os.path.join(out_dir, "pred_reg_post_polygons.geojson") if a.save_geojson else None
        vec_info = _vectorize_binary_mask(
            final_u8, transform, crs, a.connectivity, out_gpkg, out_geojson
        )
        print(f"  vetorizado: {vec_info['n_polygons']:,} polígonos "
              f"({vec_info['total_area_ha']:.2f} ha) -> {out_gpkg}")

    meta_out = {
        "source_head": "regression_head_stand_membership",
        "input_raster": a.input,
        "gaussian_sigma_px": float(a.sigma),
        "gaussian_window_px": int(janela),
        "threshold": float(a.threshold),
        "min_size_px": int(a.min_size),
        "min_size_m2": round(float(a.min_size * a_px), 3),
        "connectivity": 8 if int(a.connectivity) == 2 else 4,
        "positive_pixels_final": int(final_u8.sum()),
        "scene_pct_positive": round(float(100.0 * final_u8.mean()), 4),
        "outputs": {
            "filtered_continuous_tif": caminho_f,
            "binary_mask_param_tif": caminho_b,
            "binary_mask_canonical_tif": caminho_canon,
            "vector_polygons_gpkg": vec_info["gpkg"] if vec_info else None,
            "vector_polygons_geojson": vec_info["geojson"] if vec_info else None,
        },
        "vector_summary": vec_info,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    meta_path = os.path.join(out_dir, "postprocess_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)

    print(f"Concluído em {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
