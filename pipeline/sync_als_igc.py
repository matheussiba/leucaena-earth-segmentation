"""
sync_als_igc.py
===============
Transfere SOB DEMANDA, apenas quando ausentes no pool local
(`<PHD_RUN_ROOT>/tiles/lidar/`), os produtos LiDAR pre-processados (GeoTrees/GCA)
correspondentes aos tiles de um AOI a partir de `O:\\ALS_IGC` (Windows) ou
`/mnt/o/ALS_IGC` (Linux/WSL), configuravel via `ALS_IGC_ROOT` no `.env`.

Estrutura esperada em ALS_IGC_ROOT:
  - grid_voo22.csv   (colunas: NOMENC_10K, NOMENC_5K, BLOCO) -> Voo22/<BLOCO>/<NOMENC_5K>/
  - grid_lote04.csv  (colunas: NOMENC_10K, NOMENC_5K, BLOCO) -> Lote04/<BLOCO>/<NOMENC_5K>/
  - grid_Fehidro.csv (colunas: NOMENC_2K, BLOCO)             -> Fehidro/<BLOCO>/<NOMENC_2K>/

Dentro de cada pasta de tile, busca o CHM na ordem de preferencia:
  chm_lspikefree.tif -> chm_tin.tif -> chm_highest.tif
e gera/copia (via arquivo temporario atomico) para `<PHD_RUN_ROOT>/tiles/lidar/products/`:
  1. `<stem>_CHM.tif`            (copiado de `chm_lspikefree.tif`)
  2. `<stem>_RET_PER_PULSE.tif`  (derivado de `pointdensity.tif / pulsedensity.tif`, complexidade vertical)
  3. `<stem>_GROUND_RATIO.tif`   (derivado de `grounddensity.tif / pointdensity.tif`, penetracao no solo)

Por que roda no HOST (e nao dentro do Docker Linux):
  O container Linux do Docker enxerga apenas `<PHD_RUN_ROOT>/tiles` montado em
  `/data/tiles`. Ao sincronizar no host antes do Docker, o Linux/Docker le os
  tiles diretamente em `/data/tiles/lidar/products/` sem precisar montar `O:\\`.

Uso:
  python pipeline/sync_als_igc.py --root C:/00_leucaena-earth-experiments --aoi 261002-riodaspedras
  python pipeline/sync_als_igc.py --root ... --aoi 261002-riodaspedras --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from pipeline.aoi_resolve import (  # noqa: E402
    NOMENC_FIELDS,
    _split_names,
    build_optical_pool,
    find_rgbnir_dir,
    resolve_tiles,
)

CAMPAIGN_CSVS = (
    ("Voo22", "grid_voo22.csv"),
    ("Lote04", "grid_lote04.csv"),
    ("Fehidro", "grid_Fehidro.csv"),
)
CHM_CANDIDATES = ("chm_lspikefree.tif", "chm_tin.tif", "chm_highest.tif")
DTM_CANDIDATES = ("dtm.tif", "dtm_lasdef.tif", "dtm_lasfine.tif")
POINTDENSITY_CANDIDATES = ("pointdensity.tif",)
PULSEDENSITY_CANDIDATES = ("pulsedensity.tif", "pulsedensity_lastreturn.tif")
GROUNDDENSITY_CANDIDATES = ("grounddensity.tif", "grounddensity_lasdef.tif")

DERIVED_NODATA = -9999.0
RET_PER_PULSE_MAX = 10.0

BAND2_SPECS = {
    "structural3": ((), ""),
    "pulsedensity": (PULSEDENSITY_CANDIDATES, "_PULSEDENSITY.tif"),
    "pointdensity": (POINTDENSITY_CANDIDATES, "_POINTDENSITY.tif"),
    "none": ((), ""),
}


def default_als_igc_root() -> str:
    """Default por SO: O:/ALS_IGC no Windows, /mnt/o/ALS_IGC no Linux/WSL."""
    if os.name == "nt":
        return "O:/ALS_IGC"
    return "/mnt/o/ALS_IGC"


def load_als_root_from_env(repo: Path, explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    if os.environ.get("ALS_IGC_ROOT"):
        return Path(os.environ["ALS_IGC_ROOT"])
    env_file = repo / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "ALS_IGC_ROOT":
                val = v.strip().strip('"').strip("'")
                if val:
                    return Path(val)
    return Path(default_als_igc_root())


def _extract_aoi_tile_tokens(aoi_gpkg: Path, root: Path, nomenc_field: str | None = None) -> tuple[list[str], set[str]]:
    """Retorna (optical_10k_tiles, all_nomenc_tokens) do AOI."""
    import geopandas as gpd  # noqa: PLC0415

    tiles_dir = root / "tiles"
    rgb_dir = find_rgbnir_dir(tiles_dir)
    optical: list[str] = []
    index, stem_paths = build_optical_pool(tiles_dir)
    if stem_paths:
        try:
            optical, _ = resolve_tiles(aoi_gpkg, index, rgb_dir, nomenc_field)
        except Exception:
            optical = []

    gdf = gpd.read_file(aoi_gpkg)
    tokens: set[str] = set(optical)
    for col in NOMENC_FIELDS:
        if col not in gdf.columns:
            continue
        for v in gdf[col].tolist():
            for tok in _split_names(v):
                tokens.add(tok)
    if not optical and "NOMENC_10K" in gdf.columns:
        opt_from_gpkg: set[str] = set()
        for v in gdf["NOMENC_10K"].tolist():
            opt_from_gpkg.update(_split_names(v))
        optical = sorted(opt_from_gpkg)
    return sorted(set(optical)), tokens


def _infer_campaign_from_text(text: str | None) -> str | None:
    if not text:
        return None
    low = str(text).lower()
    if "voo22" in low or "voo_22" in low:
        return "Voo22"
    if "lote04" in low or "lote_04" in low or "lote4" in low:
        return "Lote04"
    if "fehidro" in low:
        return "Fehidro"
    return None


def _extract_gpkg_als_candidates(
    aoi_gpkg: Path, target_optical: set[str], all_tokens: set[str]
) -> list[tuple[str, str, str]]:
    """Extrai (campaign, bloco, stem) diretamente do .gpkg do AOI (colunas layer/path + BLOCO + NOMENC_*)."""
    import geopandas as gpd  # noqa: PLC0415

    gdf = gpd.read_file(aoi_gpkg)
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for _, row in gdf.iterrows():
        camp = _infer_campaign_from_text(row.get("layer")) or _infer_campaign_from_text(row.get("path"))
        if not camp:
            continue
        bloco = str(row.get("BLOCO") or "").strip()
        if bloco.lower() in ("none", "nan"):
            bloco = ""
        nom10 = str(row.get("NOMENC_10K") or "").strip()
        if nom10.lower() in ("none", "nan"):
            nom10 = ""
        stem = ""
        for col in ("NOMENC_5K", "NOMENC_2K", "NOMENC_10K"):
            v = str(row.get(col) or "").strip()
            if v and v.lower() not in ("none", "nan"):
                stem = v
                break
        if not stem or stem in seen:
            continue
        if _matches_target(stem, nom10, target_optical, all_tokens):
            seen.add(stem)
            out.append((camp, bloco, stem))
    return out


def _matches_target(stem: str, nomenc_10k: str, target_optical: set[str], all_tokens: set[str]) -> bool:
    if stem in all_tokens:
        return True
    if nomenc_10k and nomenc_10k in target_optical:
        return True
    for t in target_optical:
        if stem == t or stem.startswith(t + "-"):
            return True
    return False


def _locate_tile_dir(als_root: Path, campaign: str, bloco: str, stem: str) -> Path | None:
    """Resolve <als_root>/<campaign>/<bloco>/<stem> com fallback nas subpastas diretas de <campaign>."""
    camp_dir = als_root / campaign
    if not camp_dir.is_dir():
        return None
    if bloco:
        direct = camp_dir / bloco / stem
        if direct.is_dir():
            return direct
    # Fallback O(n_blocos): cobre divergencias pontuais de nome de bloco (ex. Fehidro EF vs ES_21..25)
    try:
        for child in camp_dir.iterdir():
            if child.is_dir():
                cand = child / stem
                if cand.is_dir():
                    return cand
    except OSError:
        pass
    return None


def _pick_first_existing(tile_dir: Path, names: tuple[str, ...]) -> Path | None:
    for nm in names:
        p = tile_dir / nm
        if p.is_file():
            return p
    return None


def _safe_is_dir(p: Path) -> bool:
    """Checa diretorio sem quebrar com PermissionError/WinError 65 em unidades de rede offline."""
    try:
        return p.is_dir()
    except OSError:
        return False


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _read_single_band_masked(path: Path):
    import numpy as np  # noqa: PLC0415
    import rasterio  # noqa: PLC0415

    with rasterio.open(path) as ds:
        arr = ds.read(1).astype(np.float32)
        nd = ds.nodata
        profile = ds.profile.copy()
    valid = np.isfinite(arr)
    if nd is not None and np.isfinite(nd):
        valid &= ~np.isclose(arr, float(nd))
    return arr, valid, profile


def _write_derived_tif(arr, profile: dict, dst: Path, description: str) -> None:
    import rasterio  # noqa: PLC0415

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    out_prof = profile.copy()
    out_prof.pop("blockxsize", None)
    out_prof.pop("blockysize", None)
    use_tiled = (arr.shape[0] >= 256 and arr.shape[1] >= 256)
    out_prof.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=DERIVED_NODATA,
        compress="deflate",
        tiled=use_tiled,
        predictor=3,
    )
    if use_tiled:
        out_prof.update(blockxsize=256, blockysize=256)
    with rasterio.open(tmp, "w", **out_prof) as out:
        out.write(arr, 1)
        out.set_band_description(1, description)
    os.replace(tmp, dst)


def _build_ratio_tif(
    num_path: Path,
    den_path: Path,
    dst: Path,
    *,
    description: str,
    vmin: float,
    vmax: float,
) -> None:
    """Computa num / den em float32 (nodata onde den <= 0 ou invalido) e salva atomicamente."""
    import numpy as np  # noqa: PLC0415

    num, num_ok, prof = _read_single_band_masked(num_path)
    den, den_ok, _ = _read_single_band_masked(den_path)
    if num.shape != den.shape:
        h = min(num.shape[0], den.shape[0])
        w = min(num.shape[1], den.shape[1])
        num, num_ok = num[:h, :w], num_ok[:h, :w]
        den, den_ok = den[:h, :w], den_ok[:h, :w]
        prof["height"] = h
        prof["width"] = w

    out = np.full(num.shape, DERIVED_NODATA, dtype=np.float32)
    valid = num_ok & den_ok & (den > 0.0) & (num >= 0.0)
    if np.any(valid):
        ratio = np.divide(num[valid], den[valid])
        np.clip(ratio, vmin, vmax, out=ratio)
        out[valid] = ratio
    _write_derived_tif(out, prof, dst, description)


def sync_als_for_aoi(
    root: Path,
    aoi: str,
    als_root: Path,
    *,
    nomenc_field: str | None = None,
    band2: str = "structural3",
    with_dtm: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> dict:
    aoi_gpkg = root / "aois" / f"{aoi}.gpkg"
    if not aoi_gpkg.is_file():
        raise SystemExit(f"[ABORT] AOI nao encontrado: {aoi_gpkg}")

    products_dir = root / "tiles" / "lidar" / "products"
    rasters_dir = root / "tiles" / "lidar" / "rasters"
    optical_tiles, all_tokens = _extract_aoi_tile_tokens(aoi_gpkg, root, nomenc_field)

    # Tiles que ja possuem raster alinhado final [CHM, INTENSITY] local nao precisam ir ao O:
    tiles_needing_sync = []
    tiles_already_aligned = []
    for t in optical_tiles:
        if (rasters_dir / f"{t}.tif").is_file() and not force:
            tiles_already_aligned.append(t)
        else:
            tiles_needing_sync.append(t)

    summary = {
        "aoi": aoi,
        "als_root": str(als_root).replace("\\", "/"),
        "als_root_accessible": None,
        "optical_tiles_total": optical_tiles,
        "tiles_already_aligned_local": tiles_already_aligned,
        "tiles_checked_for_sync": tiles_needing_sync,
        "already_in_products": [],
        "copied": [],
        "would_copy": [],
        "missing_in_als_root": [],
    }

    if not tiles_needing_sync and not force:
        print(
            f"[als-sync] Todos os {len(tiles_already_aligned)} tile(s) de '{aoi}' "
            f"ja possuem raster LiDAR alinhado em {rasters_dir} -> pulando O:\\ALS_IGC."
        )
        return summary

    # Verifica tambem se os CHMs ja estao todos em tiles/lidar/products/ antes de exigir O:
    existing_chms = {
        p.name[:-8]: p for p in products_dir.glob("*_CHM.tif")
    } if products_dir.is_dir() else {}

    als_ok = _safe_is_dir(als_root)
    summary["als_root_accessible"] = als_ok
    if not als_ok:
        # Nao aborta se ja houver CHMs locais cobrindo os tiles necessarios
        covered_local = [
            t for t in tiles_needing_sync
            if any(st == t or st.startswith(t + "-") for st in existing_chms)
        ]
        if len(covered_local) == len(tiles_needing_sync) and tiles_needing_sync:
            print(
                f"[als-sync] {als_root} indisponivel, mas CHMs locais ja existem em "
                f"{products_dir} para {covered_local}."
            )
            return summary
        hint = (
            "No WSL/Linux, monte o disco O: com `bash scripts/wsl-mount-als.sh` "
            "ou defina ALS_IGC_ROOT no .env."
            if os.name != "nt"
            else "Conecte/mapeie o disco O:\\ALS_IGC ou ajuste ALS_IGC_ROOT no .env."
        )
        print(f"[als-sync][WARN] Origem ALS_IGC inacessivel: {als_root}. {hint}")
        return summary

    target_opt_set = set(tiles_needing_sync)
    # 1) Prioridade: le (campaign, BLOCO, stem) diretamente do .gpkg do AOI (layer/path + BLOCO + NOMENC_*)
    candidates: list[tuple[str, str, str]] = _extract_gpkg_als_candidates(
        aoi_gpkg, target_opt_set, all_tokens
    )
    seen_stems: set[str] = {c[2] for c in candidates}
    if candidates:
        print(
            f"[als-sync] Resolvido direto do GPKG ({aoi_gpkg.name}): "
            f"{len(candidates)} sub-tile(s) com campanha/BLOCO explicitos."
        )

    # 2) Fallback: consulta os CSVs de grade apenas se algum tile optico nao tiver sub-tile via GPKG
    covered_opt_from_gpkg = {
        t for t in target_opt_set
        if any(st == t or st.startswith(t + "-") for _, _, st in candidates)
    }
    remaining_opt = target_opt_set - covered_opt_from_gpkg
    if remaining_opt:
        for campaign, csv_name in CAMPAIGN_CSVS:
            csv_path = als_root / csv_name
            if not csv_path.is_file():
                continue
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    nom10 = (row.get("NOMENC_10K") or "").strip()
                    stem = (row.get("NOMENC_5K") or row.get("NOMENC_2K") or nom10).strip()
                    bloco = (row.get("BLOCO") or "").strip()
                    if not stem or stem in seen_stems:
                        continue
                    if _matches_target(stem, nom10, remaining_opt, all_tokens):
                        seen_stems.add(stem)
                        candidates.append((campaign, bloco, stem))

    if not candidates:
        print(
            f"[als-sync] Nenhum tile correspondente a {tiles_needing_sync} "
            f"encontrado nos CSVs de {als_root}."
        )
        return summary

    print(
        f"[als-sync] Origem: {als_root} | AOI '{aoi}' -> {len(candidates)} "
        f"sub-tile(s) resolvido(s) para {tiles_needing_sync}"
    )

    band2_key = (band2 or "structural3").strip().lower()
    if band2_key not in BAND2_SPECS:
        raise SystemExit(
            f"[ABORT] --products/--band2 invalido: {band2_key} "
            "(use structural3|pulsedensity|pointdensity|none)"
        )
    b2_cands, b2_suffix = BAND2_SPECS[band2_key]
    use_structural3 = (band2_key == "structural3")

    for campaign, bloco, stem in sorted(candidates, key=lambda x: x[2]):
        dst_chm = products_dir / f"{stem}_CHM.tif"
        dst_rpp = (products_dir / f"{stem}_RET_PER_PULSE.tif") if use_structural3 else None
        dst_gr = (products_dir / f"{stem}_GROUND_RATIO.tif") if use_structural3 else None
        dst_b2 = (products_dir / f"{stem}{b2_suffix}") if b2_suffix else None
        dst_dtm = products_dir / f"{stem}_MDT.tif"
        need_chm = force or (not dst_chm.is_file())
        need_rpp = (dst_rpp is not None) and (force or (not dst_rpp.is_file()))
        need_gr = (dst_gr is not None) and (force or (not dst_gr.is_file()))
        need_b2 = (dst_b2 is not None) and (force or (not dst_b2.is_file()))
        need_dtm = with_dtm and (force or (not dst_dtm.is_file()))

        if not need_chm and not need_rpp and not need_gr and not need_b2 and not need_dtm:
            summary["already_in_products"].append(stem)
            continue

        tile_dir = _locate_tile_dir(als_root, campaign, bloco, stem)
        if tile_dir is None:
            summary["missing_in_als_root"].append(f"{campaign}/{bloco}/{stem}")
            print(f"  [MISS] pasta nao encontrada: {als_root / campaign / bloco / stem}")
            continue

        if need_chm:
            src_chm = _pick_first_existing(tile_dir, CHM_CANDIDATES)
            if src_chm is None:
                summary["missing_in_als_root"].append(f"{tile_dir} (sem chm_*.tif)")
                print(f"  [MISS] sem chm_*.tif em {tile_dir}")
            elif dry_run:
                summary["would_copy"].append({"src": str(src_chm), "dst": str(dst_chm)})
                print(f"  [dry-run] COPY {src_chm} -> {dst_chm}")
            else:
                print(f"  [COPY] {src_chm.name} ({campaign}/{bloco}/{stem}) -> {dst_chm.name}")
                _atomic_copy(src_chm, dst_chm)
                summary["copied"].append({"src": str(src_chm), "dst": str(dst_chm)})

        if need_rpp and dst_rpp is not None:
            src_pt = _pick_first_existing(tile_dir, POINTDENSITY_CANDIDATES)
            src_pu = _pick_first_existing(tile_dir, PULSEDENSITY_CANDIDATES)
            if src_pt is None or src_pu is None:
                summary["missing_in_als_root"].append(f"{tile_dir} (sem pointdensity/pulsedensity)")
                print(f"  [MISS] sem pointdensity/pulsedensity em {tile_dir}")
            elif dry_run:
                summary["would_copy"].append({
                    "src": f"{src_pt.name}/{src_pu.name}", "dst": str(dst_rpp)
                })
                print(f"  [dry-run] DERIVE {src_pt.name}/{src_pu.name} -> {dst_rpp}")
            else:
                print(f"  [DERIVE] {src_pt.name}/{src_pu.name} ({campaign}/{bloco}/{stem}) -> {dst_rpp.name}")
                _build_ratio_tif(
                    src_pt, src_pu, dst_rpp,
                    description="RET_PER_PULSE", vmin=0.0, vmax=RET_PER_PULSE_MAX,
                )
                summary["copied"].append({"src": f"{src_pt}/{src_pu.name}", "dst": str(dst_rpp)})

        if need_gr and dst_gr is not None:
            src_gd = _pick_first_existing(tile_dir, GROUNDDENSITY_CANDIDATES)
            src_pt = _pick_first_existing(tile_dir, POINTDENSITY_CANDIDATES)
            if src_gd is None or src_pt is None:
                summary["missing_in_als_root"].append(f"{tile_dir} (sem grounddensity/pointdensity)")
                print(f"  [MISS] sem grounddensity/pointdensity em {tile_dir}")
            elif dry_run:
                summary["would_copy"].append({
                    "src": f"{src_gd.name}/{src_pt.name}", "dst": str(dst_gr)
                })
                print(f"  [dry-run] DERIVE {src_gd.name}/{src_pt.name} -> {dst_gr}")
            else:
                print(f"  [DERIVE] {src_gd.name}/{src_pt.name} ({campaign}/{bloco}/{stem}) -> {dst_gr.name}")
                _build_ratio_tif(
                    src_gd, src_pt, dst_gr,
                    description="GROUND_RATIO", vmin=0.0, vmax=1.0,
                )
                summary["copied"].append({"src": f"{src_gd}/{src_pt.name}", "dst": str(dst_gr)})

        if need_b2 and dst_b2 is not None:
            src_b2 = _pick_first_existing(tile_dir, b2_cands)
            if src_b2 is None:
                summary["missing_in_als_root"].append(f"{tile_dir} (sem {b2_cands[0]})")
                print(f"  [MISS] sem {b2_cands[0]} em {tile_dir}")
            elif dry_run:
                summary["would_copy"].append({"src": str(src_b2), "dst": str(dst_b2)})
                print(f"  [dry-run] COPY {src_b2} -> {dst_b2}")
            else:
                print(f"  [COPY] {src_b2.name} ({campaign}/{bloco}/{stem}) -> {dst_b2.name}")
                _atomic_copy(src_b2, dst_b2)
                summary["copied"].append({"src": str(src_b2), "dst": str(dst_b2)})

        if need_dtm:
            src_dtm = _pick_first_existing(tile_dir, DTM_CANDIDATES)
            if src_dtm is not None:
                if dry_run:
                    summary["would_copy"].append({"src": str(src_dtm), "dst": str(dst_dtm)})
                    print(f"  [dry-run] COPY {src_dtm} -> {dst_dtm}")
                else:
                    print(f"  [COPY] {src_dtm.name} ({campaign}/{bloco}/{stem}) -> {dst_dtm.name}")
                    _atomic_copy(src_dtm, dst_dtm)
                    summary["copied"].append({"src": str(src_dtm), "dst": str(dst_dtm)})

    print(
        f"[als-sync] Concluido: ja_locais={len(summary['already_in_products'])} | "
        f"copiados={len(summary['copied'])} | dry_run={len(summary['would_copy'])} | "
        f"ausentes={len(summary['missing_in_als_root'])}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", required=True, help="PHD_RUN_ROOT")
    ap.add_argument("--aoi", required=True, help="Nome do AOI (aois/<aoi>.gpkg)")
    ap.add_argument("--als-root", default=None,
                    help="Raiz ALS_IGC (default: ALS_IGC_ROOT no .env ou O:/ALS_IGC [Win] / /mnt/o/ALS_IGC [Linux])")
    ap.add_argument("--nomenc-field", default=None)
    ap.add_argument("--products", "--band2", dest="band2", default="structural3",
                    choices=["structural3", "pulsedensity", "pointdensity", "none"],
                    help="Produtos gerados de ALS_IGC (default: structural3 -> _CHM, _RET_PER_PULSE, _GROUND_RATIO)")
    ap.add_argument("--with-dtm", action="store_true",
                    help="Copia tambem dtm.tif -> <stem>_MDT.tif (default: apenas CHM)")
    ap.add_argument("--force", action="store_true",
                    help="Re-copia mesmo se o arquivo ja existir em tiles/lidar/products")
    ap.add_argument("--dry-run", action="store_true",
                    help="Apenas simula e lista os arquivos que seriam transferidos")
    ap.add_argument("--json", action="store_true", help="Imprime resumo final em JSON")
    a = ap.parse_args()

    als_root = load_als_root_from_env(REPO, a.als_root)
    res = sync_als_for_aoi(
        Path(a.root),
        a.aoi,
        als_root,
        nomenc_field=a.nomenc_field,
        band2=a.band2,
        with_dtm=a.with_dtm,
        force=a.force,
        dry_run=a.dry_run,
    )
    if a.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
