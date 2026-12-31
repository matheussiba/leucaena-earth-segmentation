"""
eval_leucaena.py
================
Avaliação rigorosa e livre de vazamento (HOLDOUT REAL = exclusivamente nos 20%
de polígonos de teste `ITCs_labels_test.tif > 0`, excluindo explicitamente 100%
dos pixels de treino `ITCs_labels_train.tif > 0`).

Avalia SEPARADAMENTE e com nomes inequívocos as duas cabeças do modelo multitask:
  1. Segmentation Head (`pred_class.tif`):
       `seg_holdout_f1`, `seg_holdout_iou`, `seg_holdout_precision`,
       `seg_holdout_recall`, `seg_scene_pct_class`
  2. Regression Head pós-processada (`pred_reg_post_mask.tif` / `pred_dist_bin_*.tif`)
     e vetorizada (`pred_reg_post_polygons.gpkg` / `.geojson`):
       `reg_post_holdout_f1`, `reg_post_holdout_iou`, `reg_post_holdout_precision`,
       `reg_post_holdout_recall`, `reg_post_scene_pct_class`,
       `reg_vec_holdout_f1`, `reg_vec_holdout_iou`, `reg_vec_holdout_precision`,
       `reg_vec_holdout_recall`, `reg_raw_holdout_mae`, `reg_raw_holdout_rmse`

Salva em cada pasta de predição (`predictions/<aoi>/`):
  - `evaluation_holdout.json` (métricas completas + lista auditável dos IDs dos
    polígonos de teste avaliados e contagens de pixels)
  - `evaluation_holdout.csv`  (tabela comparativa das saídas no holdout)

Uso:
  python scripts/phd-run/eval_leucaena.py --root PHD_RUN_ROOT
  python scripts/phd-run/eval_leucaena.py --pred-dir PATH --masks-dir PATH [--class 1]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _miniyaml as yaml  # noqa: E402


def _binary_scores(pred_pos_1d, gt_pos_1d) -> dict:
    import numpy as np  # noqa: PLC0415

    p = np.asarray(pred_pos_1d, dtype=bool)
    g = np.asarray(gt_pos_1d, dtype=bool)
    tp = int((p & g).sum())
    fp = int((p & (~g)).sum())
    fn = int(((~p) & g).sum())
    tn = int(((~p) & (~g)).sum())
    denom_iou = tp + fp + fn
    denom_p = tp + fp
    denom_r = tp + fn
    iou = (tp / denom_iou) if denom_iou > 0 else 0.0
    prec = (tp / denom_p) if denom_p > 0 else 0.0
    rec = (tp / denom_r) if denom_r > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": round(float(iou), 6),
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "f1": round(float(f1), 6),
    }


def _boundary_f1_multi(pred_mask_2d, gt_mask_2d, eval_mask_2d, px_size_m: float, tols_m=(1.0, 2.0)) -> list[float]:
    """Boundary F1 (BF1) no holdout para multiplas tolerancias em uma unica passada de EDT."""
    import numpy as np  # noqa: PLC0415
    from scipy.ndimage import binary_erosion, distance_transform_edt  # noqa: PLC0415

    ys, xs = np.nonzero(eval_mask_2d)
    if ys.size == 0:
        return [0.0 for _ in tols_m]
    max_tol_px = max(1.0, float(max(tols_m)) / max(float(px_size_m), 1e-6))
    pad = int(np.ceil(max_tol_px)) + 2
    h, w = eval_mask_2d.shape
    r0, r1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    c0, c1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    p_sub = np.asarray(pred_mask_2d[r0:r1, c0:c1], dtype=bool)
    g_sub = np.asarray(gt_mask_2d[r0:r1, c0:c1], dtype=bool)
    e_sub = np.asarray(eval_mask_2d[r0:r1, c0:c1], dtype=bool)

    gt_b = g_sub & (~binary_erosion(g_sub)) & e_sub
    pred_b = p_sub & (~binary_erosion(p_sub)) & e_sub
    n_gt = int(gt_b.sum())
    n_pr = int(pred_b.sum())
    if n_gt == 0 and n_pr == 0:
        return [1.0 for _ in tols_m]
    if n_gt == 0 or n_pr == 0:
        return [0.0 for _ in tols_m]

    d_to_gt = distance_transform_edt(~gt_b)[pred_b]
    d_to_pr = distance_transform_edt(~pred_b)[gt_b]
    res = []
    for tm in tols_m:
        tol_px = max(1.0, float(tm) / max(float(px_size_m), 1e-6))
        bp = float((d_to_gt <= tol_px).mean())
        br = float((d_to_pr <= tol_px).mean())
        bf1 = (2.0 * bp * br / (bp + br)) if (bp + br) > 0 else 0.0
        res.append(round(float(bf1), 6))
    return res


def _boundary_f1(pred_mask_2d, gt_mask_2d, eval_mask_2d, px_size_m: float, tol_m: float = 1.0) -> float:
    return _boundary_f1_multi(pred_mask_2d, gt_mask_2d, eval_mask_2d, px_size_m, tols_m=(tol_m,))[0]


def _pr_auc_exact(scores_1d, gt_pos_1d) -> float:
    """Average Precision (PR-AUC) exata com tratamento de empates (identica ao sklearn)."""
    import numpy as np  # noqa: PLC0415

    s = np.asarray(scores_1d, dtype=np.float32)
    g = np.asarray(gt_pos_1d, dtype=bool)
    valid = np.isfinite(s)
    s = s[valid]
    g = g[valid]
    n_pos = int(g.sum())
    if n_pos == 0 or s.size == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    g_ord = g[order]
    distinct = np.flatnonzero(np.diff(s_ord))
    idx = np.r_[distinct, s_ord.size - 1]
    tps = np.cumsum(g_ord, dtype=np.float64)[idx]
    fps = (1.0 + idx.astype(np.float64)) - tps
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return round(float(np.sum((rec - rec_prev) * prec)), 6)


def _find_reg_post_raster(pred_dir: Path) -> Path | None:
    canon = pred_dir / "pred_reg_post_mask.tif"
    if canon.is_file():
        return canon
    bins = sorted(pred_dir.glob("pred_dist_bin_*.tif"))
    return bins[-1] if bins else None


def _find_reg_post_vector(pred_dir: Path) -> Path | None:
    for name in ("pred_reg_post_polygons.gpkg", "pred_reg_post_polygons.geojson"):
        cand = pred_dir / name
        if cand.is_file():
            return cand
    return None


def _load_split_polygon_ids(masks_dir: Path) -> dict:
    """Recupera lista explícita de IDs dos polígonos de treino e teste p/ auditoria."""
    split_json = masks_dir / "polygon_splits.json"
    if split_json.is_file():
        try:
            d = json.loads(split_json.read_text(encoding="utf-8"))
            return {
                "split_mode": d.get("split_mode", "unknown"),
                "min_train_test_polygon_distance_m": d.get("min_train_test_polygon_distance_m"),
                "n_train_polygons": len(d.get("train_polygon_ids", [])),
                "n_test_holdout_polygons": len(d.get("test_polygon_ids", [])),
                "train_polygon_ids": d.get("train_polygon_ids", []),
                "test_holdout_polygon_ids": d.get("test_polygon_ids", []),
            }
        except Exception:
            pass

    # Fallback para datasets antigos (lê ITCs_crowns_{train,test}.gpkg)
    out = {
        "split_mode": "legacy_unspecified",
        "min_train_test_polygon_distance_m": None,
        "n_train_polygons": None,
        "n_test_holdout_polygons": None,
        "train_polygon_ids": [],
        "test_holdout_polygon_ids": [],
    }
    try:
        import geopandas as gpd  # noqa: PLC0415
        tr_g = masks_dir / "ITCs_crowns_train.gpkg"
        te_g = masks_dir / "ITCs_crowns_test.gpkg"
        if tr_g.is_file():
            gtr = gpd.read_file(tr_g)
            col = "poly_uid" if "poly_uid" in gtr.columns else ("instance_id" if "instance_id" in gtr.columns else None)
            out["train_polygon_ids"] = (
                [str(v) for v in gtr[col].tolist()]
                if col else [f"LEGACY_TRAIN_{i+1:04d}" for i in range(len(gtr))]
            )
            out["n_train_polygons"] = len(gtr)
        if te_g.is_file():
            gte = gpd.read_file(te_g)
            col = "poly_uid" if "poly_uid" in gte.columns else ("instance_id" if "instance_id" in gte.columns else None)
            out["test_holdout_polygon_ids"] = (
                [str(v) for v in gte[col].tolist()]
                if col else [f"LEGACY_TEST_{i+1:04d}" for i in range(len(gte))]
            )
            out["n_test_holdout_polygons"] = len(gte)
    except Exception:
        pass
    return out


def eval_pred_vs_masks(
    pred_tif_or_dir: Path,
    masks_dir: Path,
    report_class: int = 1,
    write_artifacts: bool = True,
) -> dict | None:
    """
    Avalia EXCLUSIVAMENTE no conjunto de teste holdout (`ITCs_labels_test.tif > 0`),
    removendo 100% dos pixels pertencentes a polígonos de treino (`ITCs_labels_train.tif > 0`).

    Aceita tanto o diretório `predictions/<aoi>` quanto o caminho direto de `pred_class.tif`.
    """
    import numpy as np  # noqa: PLC0415
    import rasterio  # noqa: PLC0415
    from rasterio.features import rasterize as rio_rasterize  # noqa: PLC0415

    p_in = Path(pred_tif_or_dir)
    if p_in.is_dir():
        pred_dir = p_in
        seg_tif = pred_dir / "pred_class.tif"
    else:
        seg_tif = p_in
        pred_dir = p_in.parent

    test_p = masks_dir / "ITCs_labels_test.tif"
    train_p = masks_dir / "ITCs_labels_train.tif"
    if not test_p.is_file():
        print(f"[eval][ABORT] ITCs_labels_test.tif ausente em {masks_dir} — impossível avaliar holdout.")
        return None

    reg_post_tif = _find_reg_post_raster(pred_dir)
    reg_vec_path = _find_reg_post_vector(pred_dir)
    reg_raw_tif = pred_dir / "pred_dist.tif"
    if not seg_tif.is_file() and reg_post_tif is None:
        return None

    with rasterio.open(test_p) as src_te:
        gt_te = src_te.read(1)
        ref_transform = src_te.transform
        ref_crs = src_te.crs

    gt_tr = None
    if train_p.is_file():
        with rasterio.open(train_p) as src_tr:
            gt_tr = src_tr.read(1)

    pred_seg = None
    if seg_tif.is_file():
        with rasterio.open(seg_tif) as src_seg:
            pred_seg = src_seg.read(1)

    pred_reg_post = None
    if reg_post_tif is not None and reg_post_tif.is_file():
        with rasterio.open(reg_post_tif) as src_rp:
            pred_reg_post = src_rp.read(1)

    # Alinha dimensões caso haja diferença de 1 px de borda
    arrays_shapes = [gt_te.shape]
    for arr in (gt_tr, pred_seg, pred_reg_post):
        if arr is not None:
            arrays_shapes.append(arr.shape)
    h = min(s[0] for s in arrays_shapes)
    w = min(s[1] for s in arrays_shapes)

    gt_te = gt_te[:h, :w]
    if gt_tr is not None:
        gt_tr = gt_tr[:h, :w]
    if pred_seg is not None:
        pred_seg = pred_seg[:h, :w]
    if pred_reg_post is not None:
        pred_reg_post = pred_reg_post[:h, :w]

    # ── MÁSCARA ESTRITA DE HOLDOUT (0% de treino!) ───────────────
    train_mask = (gt_tr > 0) if gt_tr is not None else np.zeros((h, w), dtype=bool)
    raw_test_mask = (gt_te > 0)
    overlap_train_test_px = int((raw_test_mask & train_mask).sum())
    holdout_mask = raw_test_mask & (~train_mask)

    n_holdout_px = int(holdout_mask.sum())
    if n_holdout_px == 0:
        print(f"[eval][WARN] Nenhum pixel de teste holdout válido em {test_p}")
        return None

    gt_holdout_pos = (gt_te[holdout_mask] == int(report_class))
    n_holdout_pos_px = int(gt_holdout_pos.sum())
    n_holdout_neg_px = int((~gt_holdout_pos).sum())

    split_audit = _load_split_polygon_ids(masks_dir)

    out: dict = {
        "eval_protocol": "strict_test_holdout_only",
        "train_pixels_excluded": True,
        "report_class": int(report_class),
        "n_test_holdout_polygons": split_audit.get("n_test_holdout_polygons"),
        "n_train_polygons": split_audit.get("n_train_polygons"),
        "split_mode": split_audit.get("split_mode"),
        "min_train_test_polygon_distance_m": split_audit.get("min_train_test_polygon_distance_m"),
        "n_holdout_labeled_px": n_holdout_px,
        "n_holdout_target_px": n_holdout_pos_px,
        "n_holdout_negative_px": n_holdout_neg_px,
        "n_overlap_train_excluded_px": overlap_train_test_px,
    }

    csv_rows = []

    # ── 1) SEGMENTATION HEAD (`pred_class.tif`) NO HOLDOUT ───────
    px_size_m = abs(float(ref_transform.a)) if ref_transform is not None else 0.25
    if ref_crs is not None and getattr(ref_crs, "is_geographic", False):
        px_size_m = 0.25
    gt_pos_2d = (gt_te == int(report_class)) & holdout_mask

    train_only_diag = {}
    if pred_seg is not None:
        seg_pos_2d = (pred_seg == int(report_class))
        seg_scores = _binary_scores(seg_pos_2d[holdout_mask], gt_holdout_pos)
        seg_bf1_1m, seg_bf1_2m = _boundary_f1_multi(seg_pos_2d, gt_pos_2d, holdout_mask, px_size_m, tols_m=(1.0, 2.0))
        seg_scene_pct = round(float(100.0 * seg_pos_2d.mean()), 4)
        out.update({
            "seg_holdout_f1": seg_scores["f1"],
            "seg_holdout_iou": seg_scores["iou"],
            "seg_holdout_precision": seg_scores["precision"],
            "seg_holdout_recall": seg_scores["recall"],
            "seg_holdout_bf1_1m": seg_bf1_1m,
            "seg_holdout_bf1_2m": seg_bf1_2m,
            "seg_holdout_tp": seg_scores["tp"],
            "seg_holdout_fp": seg_scores["fp"],
            "seg_holdout_fn": seg_scores["fn"],
            "seg_scene_pct_class": seg_scene_pct,
        })
        csv_rows.append({
            "head": "segmentation_head",
            "artifact": seg_tif.name,
            "eval_split": "test_holdout_20pct_only",
            "f1": seg_scores["f1"],
            "iou": seg_scores["iou"],
            "precision": seg_scores["precision"],
            "recall": seg_scores["recall"],
            "bf1_1m": seg_bf1_1m,
            "bf1_2m": seg_bf1_2m,
            "tp_px": seg_scores["tp"],
            "fp_px": seg_scores["fp"],
            "fn_px": seg_scores["fn"],
            "scene_pct_positive": seg_scene_pct,
        })
        if gt_tr is not None and train_mask.any():
            tr_sc = _binary_scores(
                pred_seg[train_mask] == int(report_class),
                gt_tr[train_mask] == int(report_class),
            )
            train_only_diag["segmentation_head_train_only"] = tr_sc

    # ── 2) REGRESSION HEAD PÓS-PROCESSADA (RASTER BINÁRIO) ───────
    if pred_reg_post is not None:
        rp_pos_2d = (pred_reg_post > 0)
        rp_scores = _binary_scores(rp_pos_2d[holdout_mask], gt_holdout_pos)
        rp_bf1_1m, rp_bf1_2m = _boundary_f1_multi(rp_pos_2d, gt_pos_2d, holdout_mask, px_size_m, tols_m=(1.0, 2.0))
        rp_scene_pct = round(float(100.0 * rp_pos_2d.mean()), 4)
        out.update({
            "reg_post_holdout_f1": rp_scores["f1"],
            "reg_post_holdout_iou": rp_scores["iou"],
            "reg_post_holdout_precision": rp_scores["precision"],
            "reg_post_holdout_recall": rp_scores["recall"],
            "reg_post_holdout_bf1_1m": rp_bf1_1m,
            "reg_post_holdout_bf1_2m": rp_bf1_2m,
            "reg_post_holdout_tp": rp_scores["tp"],
            "reg_post_holdout_fp": rp_scores["fp"],
            "reg_post_holdout_fn": rp_scores["fn"],
            "reg_post_scene_pct_class": rp_scene_pct,
            "reg_post_raster": reg_post_tif.name if reg_post_tif else None,
        })
        csv_rows.append({
            "head": "regression_head_postprocessed_raster",
            "artifact": reg_post_tif.name if reg_post_tif else "",
            "eval_split": "test_holdout_20pct_only",
            "f1": rp_scores["f1"],
            "iou": rp_scores["iou"],
            "precision": rp_scores["precision"],
            "recall": rp_scores["recall"],
            "bf1_1m": rp_bf1_1m,
            "bf1_2m": rp_bf1_2m,
            "tp_px": rp_scores["tp"],
            "fp_px": rp_scores["fp"],
            "fn_px": rp_scores["fn"],
            "scene_pct_positive": rp_scene_pct,
        })
        if gt_tr is not None and train_mask.any():
            train_only_diag["regression_head_post_train_only"] = _binary_scores(
                pred_reg_post[train_mask] > 0,
                gt_tr[train_mask] == int(report_class),
            )

    # ── 3) REGRESSION HEAD VETORIZADA (`.gpkg` / `.geojson`) ─────
    if reg_vec_path is not None and reg_vec_path.is_file():
        try:
            import geopandas as gpd  # noqa: PLC0415
            vgdf = gpd.read_file(reg_vec_path)
            if len(vgdf) > 0:
                if ref_crs is not None and vgdf.crs is not None and vgdf.crs != ref_crs:
                    vgdf = vgdf.to_crs(ref_crs)
                vec_burned = rio_rasterize(
                    shapes=((geom, 1) for geom in vgdf.geometry if geom is not None and not geom.is_empty),
                    out_shape=(h, w),
                    transform=ref_transform,
                    fill=0,
                    dtype=np.uint8,
                )
            else:
                vec_burned = np.zeros((h, w), dtype=np.uint8)
            rv_scores = _binary_scores(vec_burned[holdout_mask] > 0, gt_holdout_pos)
            rv_bf1_1m, rv_bf1_2m = _boundary_f1_multi(vec_burned > 0, gt_pos_2d, holdout_mask, px_size_m, tols_m=(1.0, 2.0))
            rv_scene_pct = round(float(100.0 * (vec_burned > 0).mean()), 4)
            out.update({
                "reg_vec_holdout_f1": rv_scores["f1"],
                "reg_vec_holdout_iou": rv_scores["iou"],
                "reg_vec_holdout_precision": rv_scores["precision"],
                "reg_vec_holdout_recall": rv_scores["recall"],
                "reg_vec_holdout_bf1_1m": rv_bf1_1m,
                "reg_vec_holdout_bf1_2m": rv_bf1_2m,
                "reg_vec_n_polygons": int(len(vgdf)),
                "reg_vec_file": reg_vec_path.name,
            })
            csv_rows.append({
                "head": "regression_head_vectorized_polygons",
                "artifact": reg_vec_path.name,
                "eval_split": "test_holdout_20pct_only",
                "f1": rv_scores["f1"],
                "iou": rv_scores["iou"],
                "precision": rv_scores["precision"],
                "recall": rv_scores["recall"],
                "bf1_1m": rv_bf1_1m,
                "bf1_2m": rv_bf1_2m,
                "tp_px": rv_scores["tp"],
                "fp_px": rv_scores["fp"],
                "fn_px": rv_scores["fn"],
                "scene_pct_positive": rv_scene_pct,
            })
        except Exception as exc:  # noqa: BLE001
            print(f"[eval][WARN] falha ao avaliar polígonos vetorizados ({reg_vec_path}): {exc}")

    # ── 4) ERRO CONTÍNUO DA REGRESSION HEAD (`pred_dist.tif`) ────
    dist_te_p = masks_dir / "ITCs_distance_test.tif"
    rmask_te_p = masks_dir / "ITCs_reg_mask_test.tif"
    if reg_raw_tif.is_file() and dist_te_p.is_file():
        try:
            with rasterio.open(reg_raw_tif) as sr, rasterio.open(dist_te_p) as sd:
                p_dist = sr.read(1)[:h, :w].astype(np.float32)
                g_dist = sd.read(1)[:h, :w].astype(np.float32)
            if rmask_te_p.is_file():
                with rasterio.open(rmask_te_p) as sm:
                    rm_te = (sm.read(1)[:h, :w] > 0) & (~train_mask)
            else:
                rm_te = holdout_mask
            valid_d = rm_te & np.isfinite(p_dist) & np.isfinite(g_dist)
            if valid_d.any():
                diff = p_dist[valid_d] - g_dist[valid_d]
                out["reg_raw_holdout_mae"] = round(float(np.mean(np.abs(diff))), 6)
                out["reg_raw_holdout_rmse"] = round(float(np.sqrt(np.mean(diff ** 2))), 6)
            out["reg_raw_holdout_pr_auc"] = _pr_auc_exact(p_dist[holdout_mask], gt_holdout_pos)
        except Exception as exc:  # noqa: BLE001
            print(f"[eval][WARN] falha ao calcular MAE/RMSE holdout de pred_dist.tif: {exc}")

    if write_artifacts:
        pred_dir.mkdir(parents=True, exist_ok=True)
        full_audit = {
            "summary_metrics_holdout": out,
            "holdout_polygon_audit": split_audit,
            "diagnostics_train_only_not_for_reporting": train_only_diag,
        }
        (pred_dir / "evaluation_holdout.json").write_text(
            json.dumps(full_audit, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if csv_rows:
            with (pred_dir / "evaluation_holdout.csv").open("w", newline="", encoding="utf-8") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(csv_rows)

    return out


def masks_dir_for_dataset(root: Path, dataset_id: str) -> Path | None:
    if not dataset_id:
        return None
    p = root / "datasets" / dataset_id / "masks"
    return p if p.is_dir() else None


def extract_holdout_summary(m: dict) -> dict:
    """Extrai o resumo inequívoco das duas cabeças no holdout p/ gravar em run.yaml."""
    keys = (
        "eval_protocol", "report_class",
        "n_test_holdout_polygons", "n_train_polygons", "split_mode",
        "min_train_test_polygon_distance_m",
        "seg_holdout_f1", "seg_holdout_iou", "seg_holdout_precision",
        "seg_holdout_recall", "seg_holdout_bf1_1m", "seg_holdout_bf1_2m", "seg_scene_pct_class",
        "reg_post_holdout_f1", "reg_post_holdout_iou", "reg_post_holdout_precision",
        "reg_post_holdout_recall", "reg_post_holdout_bf1_1m", "reg_post_holdout_bf1_2m", "reg_post_scene_pct_class",
        "reg_vec_holdout_f1", "reg_vec_holdout_iou", "reg_vec_holdout_precision",
        "reg_vec_holdout_recall", "reg_vec_holdout_bf1_1m", "reg_vec_holdout_bf1_2m", "reg_vec_n_polygons",
        "reg_raw_holdout_mae", "reg_raw_holdout_rmse", "reg_raw_holdout_pr_auc",
    )
    return {k: m[k] for k in keys if k in m}


def backfill_root(root: Path, report_class: int | None = None) -> int:
    """Reavalia todas as predições sob experiments/**/run-*/run.yaml estritamente no holdout."""
    n = 0
    exp_root = root / "experiments"
    for run_yaml in sorted(exp_root.rglob("run.yaml")):
        if "run-" not in run_yaml.parent.name:
            continue
        try:
            data = yaml.load(run_yaml)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {run_yaml}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        preds = data.get("predictions") or []
        if not preds:
            continue
        ds = data.get("dataset_id") or ""
        masks = masks_dir_for_dataset(root, ds)
        if masks is None:
            continue
        cfg_rc = report_class
        if cfg_rc is None:
            cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
            cfg_rc = int(cfg.get("report_class", 1) or 1)

        changed = False
        for p in preds:
            if not isinstance(p, dict):
                continue
            aoi = p.get("aoi") or ""
            out_raw = p.get("out")
            pred_dir = None
            if out_raw:
                for cand in (Path(str(out_raw).replace("/", "\\")), Path(str(out_raw))):
                    if cand.is_dir():
                        pred_dir = cand
                        break
            if pred_dir is None:
                cand_sib = run_yaml.parent / "predictions" / aoi
                if cand_sib.is_dir():
                    pred_dir = cand_sib
            if pred_dir is None:
                continue

            m = eval_pred_vs_masks(pred_dir, masks, cfg_rc, write_artifacts=True)
            if not m:
                continue
            p["metrics"] = m
            changed = True
            seg_s = (
                f"SEG[F1={m['seg_holdout_f1']:.4f} IoU={m['seg_holdout_iou']:.4f} "
                f"P={m['seg_holdout_precision']:.4f} R={m['seg_holdout_recall']:.4f}]"
                if "seg_holdout_f1" in m else "SEG[n/a]"
            )
            reg_s = (
                f"REG_POST[F1={m['reg_post_holdout_f1']:.4f} IoU={m['reg_post_holdout_iou']:.4f} "
                f"P={m['reg_post_holdout_precision']:.4f} R={m['reg_post_holdout_recall']:.4f}]"
                if "reg_post_holdout_f1" in m else "REG_POST[pendente_post]"
            )
            print(f"[eval-holdout] {run_yaml.parent.relative_to(exp_root)} aoi={aoi} | {seg_s} | {reg_s}")

        if changed:
            aoi_train = data.get("aoi_train")
            # Remove chave legada ambígua que misturava treino+teste
            data.pop("metrics_train", None)
            for p in preds:
                if p.get("aoi") == aoi_train and isinstance(p.get("metrics"), dict):
                    data["metrics_holdout"] = extract_holdout_summary(p["metrics"])
                    break
            yaml.dump(data, run_yaml)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="PHD_RUN_ROOT — reavalia todos os runs no holdout")
    ap.add_argument("--pred", help="pred_class.tif ou pasta predictions/<aoi>")
    ap.add_argument("--pred-dir", help="Pasta predictions/<aoi> contendo pred_class.tif e pred_reg_post_mask.tif")
    ap.add_argument("--masks-dir", help="datasets/<id>/masks")
    ap.add_argument("--class", dest="report_class", type=int, default=1)
    a = ap.parse_args()
    if a.root:
        n = backfill_root(Path(a.root), a.report_class)
        print(f"[OK] {n} run.yaml atualizado(s) com métricas holdout das duas cabeças")
        return
    target = a.pred_dir or a.pred
    if target and a.masks_dir:
        m = eval_pred_vs_masks(Path(target), Path(a.masks_dir), a.report_class)
        if not m:
            sys.exit("[ABORT] não foi possível avaliar (arquivos ausentes)")
        print(json.dumps(m, indent=2, ensure_ascii=False))
        return
    sys.exit("[ABORT] use --root PHD_RUN_ROOT  ou  (--pred-dir | --pred) + --masks-dir")


if __name__ == "__main__":
    main()
