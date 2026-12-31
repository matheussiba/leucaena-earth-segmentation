"""
align_lidar_to_optical.py
=========================
Passo 2 do orquestrador (abordagem C). Pega os produtos de CHM gerados pelo R
(lidR: <base>_CHM.tif) e monta o raster LiDAR final usado no treino.

Dois mundos:
  • COM optico (--optical): mosaica os CHM e alinha (warp) a grade do RGBNIR,
    pixel a pixel. Gera 2 bandas [CHM, INTENSITY].
  • SEM optico: mantem o CHM na propria grade do LiDAR (nativo), tambem 2 bandas.

INTENSITY:
  • default: gerada via PDAL dos .laz (--laz-dir), alinhada a mesma grade.
  • --no-intensity: banda 2 preenchida com zeros (mantem lidar_channels=2).

Rodar DENTRO do Docker (tem GDAL + PDAL):
  python align_lidar_to_optical.py --chm-dir <produtos_R> --optical <rgbnir.tif> \
      --laz-dir <laz> --out <lidar/rasters/CENA.tif>
  python align_lidar_to_optical.py --chm-dir <produtos_R> --no-optical \
      --no-intensity --out <lidar/rasters/CENA.tif>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
from osgeo import gdal, gdalconst

# permite importar utils.* quando rodado de /workspace
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from utils.lidar import TileGrid, build_single_writer_pipeline, run_pdal_pipeline  # noqa: E402

NODATA = -9999.0


def _args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chm-dir", required=True, help="Pasta com <base>_CHM.tif (saida do R).")
    p.add_argument("--chm-glob", default="*_CHM.tif", help="Padrao dos CHM (default: %(default)s).")
    p.add_argument("--optical", default=None, help="RGBNIR de referencia (define grade/CRS).")
    p.add_argument("--no-optical", action="store_true",
                   help="Nao alinha; mantem o CHM na grade nativa do LiDAR.")
    p.add_argument("--out", required=True, help="GeoTIFF multi-banda [CHM, RET_PER_PULSE, GROUND_RATIO] ou [CHM, INTENSITY] de saida.")
    p.add_argument("--laz-dir", default=None, help="Pasta com .laz (para gerar INTENSITY via PDAL).")
    p.add_argument("--laz-glob", default="*.la[sz]", help="Padrao dos LAZ (default: %(default)s).")
    p.add_argument("--laz-names", default=None,
                   help="Stems LAZ (virgula) a usar; filtra o pool sem pasta tmp.")
    p.add_argument("--no-intensity", action="store_true",
                   help="Nao gera intensidade; banda 2 = zeros.")
    p.add_argument("--band2-dir", default=None,
                   help="Pasta com rasters pre-processados p/ banda 2 (ex.: *_RET_PER_PULSE.tif de O:\\ALS_IGC).")
    p.add_argument("--band2-glob", default="*_RET_PER_PULSE.tif",
                   help="Padrao dos rasters de banda 2 em --band2-dir (default: %(default)s).")
    p.add_argument("--band2-name", default="RET_PER_PULSE",
                   help="Descricao da banda 2 gravada no GeoTIFF (default: RET_PER_PULSE).")
    p.add_argument("--band3-dir", default=None,
                   help="Pasta opcional com rasters pre-processados p/ banda 3 (ex.: *_GROUND_RATIO.tif de O:\\ALS_IGC).")
    p.add_argument("--band3-glob", default="*_GROUND_RATIO.tif",
                   help="Padrao dos rasters de banda 3 em --band3-dir (default: %(default)s).")
    p.add_argument("--band3-name", default="GROUND_RATIO",
                   help="Descricao da banda 3 gravada no GeoTIFF (default: GROUND_RATIO).")
    p.add_argument("--laz-epsg", type=int, default=None,
                   help="EPSG dos LAZ sem CRS embutido (default: do optico).")
    p.add_argument("--resolution", type=float, default=1.0,
                   help="Resolucao nativa PDAL p/ intensidade (m).")
    return p.parse_args()


def _build_vrt(tifs, vrt_path):
    gdal.BuildVRT(vrt_path, tifs,
                  options=gdal.BuildVRTOptions(srcNodata=NODATA, VRTNodata=NODATA))
    return vrt_path


def _warp(src, grid: TileGrid, dst, resample):
    opts = gdal.WarpOptions(
        format="GTiff", width=grid.width, height=grid.height,
        outputBounds=(grid.xmin, grid.ymin, grid.xmax, grid.ymax),
        dstSRS=grid.projection_wkt, resampleAlg=resample,
        srcNodata=NODATA, dstNodata=NODATA,
        creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"],
        warpMemoryLimit=512,
    )
    if gdal.Warp(dst, src, options=opts) is None:
        raise RuntimeError(f"gdal.Warp falhou: {src} -> {dst}")


def _grid_from_tif(path) -> TileGrid:
    return TileGrid.from_geotiff(path)


def _laz_bounds(laz, in_srs, buffer_m):
    import pdal
    reader = {"type": "readers.las", "filename": laz}
    if in_srs is not None:
        reader["default_srs"] = f"EPSG:{in_srs}"
    pl = pdal.Pipeline(json.dumps({"pipeline": [reader]}))
    qi = pl.quickinfo
    info = qi.get("readers.las") or next(iter(qi.values()))
    b = info["bounds"]
    return (b["minx"] - buffer_m, b["maxx"] + buffer_m,
            b["miny"] - buffer_m, b["maxy"] + buffer_m)


def _intensity_mosaic(laz_paths, target_epsg, laz_epsg, res, tmp):
    """Gera intensidade nativa por LAZ e devolve um VRT mosaicado."""
    int_tifs = []
    for laz in laz_paths:
        stem = os.path.splitext(os.path.basename(laz))[0]
        out = os.path.join(tmp, f"{stem}_int.tif")
        try:
            bounds = _laz_bounds(laz, laz_epsg, buffer_m=res * 2.0)
            pipe = build_single_writer_pipeline(
                laz_path=laz, out_path=out, product="intensity",
                resolution_m=res, target_epsg=target_epsg, bounds=bounds, in_srs=laz_epsg,
            )
            run_pdal_pipeline(pipe)
            if os.path.isfile(out):
                int_tifs.append(out)
                print(f"  int ok: {stem}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] intensidade falhou p/ {stem}: {exc}")
    if not int_tifs:
        return None
    return _build_vrt(int_tifs, os.path.join(tmp, "int_mosaic.vrt"))


def _stack_bands(band_specs: list[tuple[str, str | None]], out_path: str, grid: TileGrid):
    """Empilha N bandas float32 (ex.: [CHM, RET_PER_PULSE, GROUND_RATIO] ou [CHM, INTENSITY])."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n_bands = len(band_specs)
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(out_path, grid.width, grid.height, n_bands, gdal.GDT_Float32,
                    options=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER", "PREDICTOR=3"])
    ds.SetGeoTransform(grid.geo_transform)
    ds.SetProjection(grid.projection_wkt)

    stats = []
    chm_covered = 0
    total_px = grid.width * grid.height
    for idx, (desc, src_path) in enumerate(band_specs, start=1):
        if src_path is not None:
            src_ds = gdal.Open(src_path, gdalconst.GA_ReadOnly)
            arr = src_ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
            arr[np.isclose(arr, NODATA)] = 0.0
            arr[~np.isfinite(arr)] = 0.0
            src_ds = None
        else:
            arr = np.zeros((grid.height, grid.width), dtype=np.float32)
        b = ds.GetRasterBand(idx)
        b.SetDescription(desc)
        b.SetNoDataValue(NODATA)
        b.WriteArray(arr)
        if idx == 1:
            chm_covered = int((arr > 0).sum())
            total_px = int(arr.size)
        stats.append({
            "band": idx, "name": desc,
            "min": float(arr.min()), "max": float(arr.max()), "mean": float(arr.mean()),
        })

    ds.FlushCache()
    ds = None
    return {"bands": stats, "covered": chm_covered, "total": total_px}


def main():
    a = _args()
    chm_tifs = sorted(glob.glob(os.path.join(a.chm_dir, a.chm_glob)))
    if not chm_tifs:
        raise SystemExit(f"[ABORT] nenhum CHM em {a.chm_dir}/{a.chm_glob} "
                         f"(rode o passo R primeiro).")
    print(f"CHM products: {len(chm_tifs)} em {a.chm_dir}")

    tmp = tempfile.mkdtemp(prefix="lidar_align_")
    chm_vrt = _build_vrt(chm_tifs, os.path.join(tmp, "chm_mosaic.vrt"))

    use_optical = (not a.no_optical) and a.optical
    if use_optical:
        if not os.path.isfile(a.optical):
            raise SystemExit(f"[ABORT] optico nao encontrado: {a.optical}")
        grid = _grid_from_tif(a.optical)
        laz_epsg = a.laz_epsg if a.laz_epsg is not None else grid.epsg_code
        print(f"ALINHANDO ao optico: {grid.width}x{grid.height} EPSG:{grid.epsg_code}")
        chm_grid = os.path.join(tmp, "chm_grid.tif")
        # near (nao bilinear): evita espalhar CHM inventado para dentro de gaps
        _warp(chm_vrt, grid, chm_grid, "near")
    else:
        print("SEM optico: mantendo CHM na grade nativa do LiDAR.")
        chm_grid = os.path.join(tmp, "chm_native.tif")
        gdal.Translate(chm_grid, chm_vrt,
                       options=gdal.TranslateOptions(
                           creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"]))
        grid = _grid_from_tif(chm_grid)
        laz_epsg = a.laz_epsg if a.laz_epsg is not None else grid.epsg_code

    band2_grid = None
    band2_desc = a.band2_name
    # Prioriza --band2-dir quando explicitamente fornecido (ex.: RET_PER_PULSE de O:\ALS_IGC);
    # caso contrario, tenta gerar INTENSITY via PDAL a partir de --laz-dir.
    if (not a.no_intensity) and a.band2_dir:
        b2_tifs = sorted(glob.glob(os.path.join(a.band2_dir, a.band2_glob)))
        if b2_tifs:
            print(f"Usando {len(b2_tifs)} raster(s) pre-processado(s) para banda 2 ({band2_desc})...")
            b2_vrt = _build_vrt(b2_tifs, os.path.join(tmp, "band2_mosaic.vrt"))
            band2_grid = os.path.join(tmp, "band2_grid.tif")
            _warp(b2_vrt, grid, band2_grid, "near")
        else:
            print(f"[WARN] nenhum raster de banda 2 em {a.band2_dir}/{a.band2_glob}; tentando --laz-dir ou zeros.")

    if band2_grid is None and (not a.no_intensity) and a.laz_dir:
        laz_paths = sorted(glob.glob(os.path.join(a.laz_dir, a.laz_glob)))
        if a.laz_names:
            want = {n.strip() for n in a.laz_names.split(",") if n.strip()}
            laz_paths = [p for p in laz_paths
                         if os.path.splitext(os.path.basename(p))[0] in want]
        if laz_paths:
            print(f"Gerando INTENSITY de {len(laz_paths)} LAZ (PDAL)...")
            int_vrt = _intensity_mosaic(laz_paths, grid.epsg_code, laz_epsg, a.resolution, tmp)
            if int_vrt is not None:
                band2_grid = os.path.join(tmp, "int_grid.tif")
                _warp(int_vrt, grid, band2_grid, "average")
                band2_desc = "INTENSITY"
        else:
            print(f"[WARN] nenhum LAZ em {a.laz_dir}; banda 2 = zeros.")
    elif band2_grid is None and a.no_intensity:
        print("Banda 2 desativada (--no-intensity): banda 2 = zeros.")
    elif band2_grid is None and not a.laz_dir and not a.band2_dir:
        print("[WARN] sem --laz-dir nem --band2-dir; banda 2 = zeros.")

    band_specs: list[tuple[str, str | None]] = [
        ("CHM", chm_grid),
        (band2_desc, band2_grid),
    ]

    if a.band3_dir:
        b3_tifs = sorted(glob.glob(os.path.join(a.band3_dir, a.band3_glob)))
        band3_grid = None
        if b3_tifs:
            print(f"Usando {len(b3_tifs)} raster(s) pre-processado(s) para banda 3 ({a.band3_name})...")
            b3_vrt = _build_vrt(b3_tifs, os.path.join(tmp, "band3_mosaic.vrt"))
            band3_grid = os.path.join(tmp, "band3_grid.tif")
            _warp(b3_vrt, grid, band3_grid, "near")
        else:
            print(f"[WARN] nenhum raster de banda 3 em {a.band3_dir}/{a.band3_glob}; banda 3 = zeros.")
        band_specs.append((a.band3_name, band3_grid))

    m = _stack_bands(band_specs, a.out, grid)
    print(f"\nLiDAR final ({len(band_specs)} bandas) -> {a.out}")
    for bs in m["bands"]:
        print(f"  B{bs['band']} {bs['name']}: min={bs['min']:.3f} max={bs['max']:.3f} mean={bs['mean']:.3f}")
    print(f"cobertura (CHM>0): {m['covered']:,}/{m['total']:,} "
          f"({100.0 * m['covered'] / max(m['total'], 1):.1f}%)")


if __name__ == "__main__":
    main()
