"""
build-registry-report.py
=========================
Varre todos os experiments/**/run-*/run.yaml do PHD_RUN_ROOT (ou de um
subdiretorio especifico via --exp-subdir) e gera:
  - summary.csv  (uma linha por run com metadados de arquitetura, hiperparametros
                  e metricas HOLDOUT separadas e inequivocas para as duas cabecas:
                  Segmentation Head e Regression Head pos-processada/vetorizada)
  - summary.md   (tabelas legiveis + rankings holdout separados por cabeca)

Uso:
  python reports/build-registry-report.py --root C:/00_leucaena-earth-experiments
  python reports/build-registry-report.py --root C:/00_leucaena-earth-experiments \
      --exp-subdir igarss_20261230_163000 \
      --out-dir C:/00_leucaena-earth-experiments/experiments/igarss_20261230_163000
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts" / "phd-run"))
import _miniyaml as yaml  # noqa: E402


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _cfg(r: dict) -> dict:
    c = r.get("config")
    return c if isinstance(c, dict) else {}


def _arch(r: dict) -> dict:
    a = r.get("architecture")
    return a if isinstance(a, dict) else {}


def _tsum(r: dict) -> dict:
    t = r.get("training_summary")
    return t if isinstance(t, dict) else {}


def _phase_minutes(r: dict, phase: str) -> float | str:
    from datetime import datetime  # noqa: PLC0415

    ts = r.get("timestamps")
    if not isinstance(ts, dict):
        return ""
    ph = ts.get(phase)
    if not isinstance(ph, dict):
        return ""
    s, f = ph.get("started"), ph.get("finished")
    if not s or not f:
        return ""
    try:
        t0 = datetime.fromisoformat(str(s))
        t1 = datetime.fromisoformat(str(f))
        return round(max(0.0, (t1 - t0).total_seconds() / 60.0), 2)
    except Exception:
        return ""


def collect(root: Path, exp_subdir: str | None = None) -> list[dict]:
    rows = []
    exp_root = root / "experiments"
    scan_root = (exp_root / exp_subdir) if exp_subdir else exp_root
    if not scan_root.is_dir():
        return rows

    for run_yaml in sorted(scan_root.rglob("run.yaml")):
        if "run-" not in run_yaml.parent.name:
            continue
        if "_prep" in run_yaml.parts:
            continue
        try:
            d = yaml.load(run_yaml)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {run_yaml}: {exc}")
            continue
        if not isinstance(d, dict):
            continue
        d["_path"] = run_yaml
        try:
            d["_rel"] = str(run_yaml.parent.relative_to(exp_root)).replace("\\", "/")
        except ValueError:
            d["_rel"] = str(run_yaml.parent)
        snap = run_yaml.parent / "experiment.yaml"
        cfg_json = run_yaml.parent / "config.json"
        d["_has_snapshot"] = snap.is_file()
        d["_has_config_json"] = cfg_json.is_file()

        if "config" not in d and snap.is_file():
            try:
                sc = yaml.load(snap)
                if isinstance(sc, dict):
                    d["config"] = {
                        k: sc[k] for k in (
                            "network", "task", "latefusion", "fusion", "patch_size",
                            "epochs", "lr", "label_smoothing", "seed",
                            "num_classes", "report_class",
                        ) if k in sc
                    }
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] snapshot {snap}: {exc}")

        if cfg_json.is_file() and "architecture" not in d:
            try:
                jc = json.loads(cfg_json.read_text(encoding="utf-8"))
                if isinstance(jc.get("architecture_metadata"), dict):
                    d["architecture"] = jc["architecture_metadata"]
                if isinstance(jc.get("training_summary"), dict) and "training_summary" not in d:
                    d["training_summary"] = jc["training_summary"]
            except Exception:
                pass

        rows.append(d)
    return rows


def _holdout_metrics(r: dict) -> dict:
    """Retorna exclusivamente metricas de HOLDOUT (nunca mistura treino+teste)."""
    mh = r.get("metrics_holdout")
    if isinstance(mh, dict) and (
        "seg_holdout_f1" in mh or "reg_post_holdout_f1" in mh
    ):
        return dict(mh)

    aoi = r.get("aoi_train")
    for p in (r.get("predictions") or []):
        if p.get("aoi") == aoi and isinstance(p.get("metrics"), dict):
            m = p["metrics"]
            if m.get("eval_protocol") == "strict_test_holdout_only" or "seg_holdout_f1" in m:
                return dict(m)
    return {}


def write_csv(rows: list[dict], out: Path):
    cols = [
        "network", "experiment", "run", "rel_path", "profile", "aoi_train", "dataset_id",
        "status", "has_snapshot", "has_config_json",
        "encoder_backbone", "initialization", "uses_imagenet_weights", "trainable_params",
        "epochs", "lr", "effective_batch_size", "patch_size", "label_smoothing", "seed",
        "task", "latefusion", "fusion", "concat_reg_to_seg", "rgb_bands", "lidar_bands",
        "reg_mask_source", "split_mode",
        "n_train_polygons", "n_test_holdout_polygons",
        "train_minutes", "predict_minutes",
        "best_epoch", "best_val_loss", "final_learned_w_reg", "final_learned_w_seg",
        "seg_holdout_f1", "seg_holdout_iou", "seg_holdout_precision", "seg_holdout_recall",
        "seg_holdout_bf1_1m", "seg_holdout_bf1_2m", "seg_scene_pct_class",
        "reg_post_holdout_f1", "reg_post_holdout_iou", "reg_post_holdout_precision",
        "reg_post_holdout_recall", "reg_post_holdout_bf1_1m", "reg_post_holdout_bf1_2m",
        "reg_post_scene_pct_class",
        "reg_vec_holdout_f1", "reg_vec_holdout_iou", "reg_vec_holdout_precision",
        "reg_vec_holdout_recall", "reg_vec_holdout_bf1_1m", "reg_vec_holdout_bf1_2m",
        "reg_vec_n_polygons",
        "reg_raw_holdout_mae", "reg_raw_holdout_rmse", "reg_raw_holdout_pr_auc",
        "n_predictions", "predict_aois",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            mh = _holdout_metrics(r)
            c = _cfg(r)
            a = _arch(r)
            t = _tsum(r)
            preds = r.get("predictions") or []
            w.writerow({
                "network": r.get("network", ""),
                "experiment": r.get("experiment", ""),
                "run": r.get("run", ""),
                "rel_path": r.get("_rel", ""),
                "profile": r.get("profile", ""),
                "aoi_train": r.get("aoi_train", ""),
                "dataset_id": r.get("dataset_id", ""),
                "status": r.get("status", ""),
                "has_snapshot": r.get("_has_snapshot", False),
                "has_config_json": r.get("_has_config_json", False),
                "encoder_backbone": a.get("encoder_backbone", ""),
                "initialization": a.get("initialization", ""),
                "uses_imagenet_weights": a.get("uses_imagenet_weights", ""),
                "trainable_params": a.get("trainable_parameters_total", ""),
                "epochs": c.get("epochs", ""),
                "lr": c.get("lr", ""),
                "effective_batch_size": c.get("effective_batch_size", c.get("batch_size_physical", "")),
                "patch_size": c.get("patch_size", ""),
                "label_smoothing": c.get("label_smoothing", ""),
                "seed": c.get("seed", ""),
                "task": c.get("task", ""),
                "latefusion": c.get("latefusion", ""),
                "fusion": c.get("fusion", ""),
                "concat_reg_to_seg": c.get("concat_reg_to_seg", ""),
                "rgb_bands": c.get("rgb_bands", ""),
                "lidar_bands": c.get("lidar_bands", ""),
                "reg_mask_source": c.get("reg_mask_source", ""),
                "split_mode": mh.get("split_mode", c.get("split_mode", "")),
                "n_train_polygons": mh.get("n_train_polygons", ""),
                "n_test_holdout_polygons": mh.get("n_test_holdout_polygons", ""),
                "train_minutes": _phase_minutes(r, "train"),
                "predict_minutes": _phase_minutes(r, "predict"),
                "best_epoch": t.get("best_epoch", ""),
                "best_val_loss": t.get("best_val_loss", ""),
                "final_learned_w_reg": t.get("final_learned_w_reg", ""),
                "final_learned_w_seg": t.get("final_learned_w_seg", ""),
                "seg_holdout_f1": mh.get("seg_holdout_f1", ""),
                "seg_holdout_iou": mh.get("seg_holdout_iou", ""),
                "seg_holdout_precision": mh.get("seg_holdout_precision", ""),
                "seg_holdout_recall": mh.get("seg_holdout_recall", ""),
                "seg_holdout_bf1_1m": mh.get("seg_holdout_bf1_1m", ""),
                "seg_holdout_bf1_2m": mh.get("seg_holdout_bf1_2m", ""),
                "seg_scene_pct_class": mh.get("seg_scene_pct_class", ""),
                "reg_post_holdout_f1": mh.get("reg_post_holdout_f1", ""),
                "reg_post_holdout_iou": mh.get("reg_post_holdout_iou", ""),
                "reg_post_holdout_precision": mh.get("reg_post_holdout_precision", ""),
                "reg_post_holdout_recall": mh.get("reg_post_holdout_recall", ""),
                "reg_post_holdout_bf1_1m": mh.get("reg_post_holdout_bf1_1m", ""),
                "reg_post_holdout_bf1_2m": mh.get("reg_post_holdout_bf1_2m", ""),
                "reg_post_scene_pct_class": mh.get("reg_post_scene_pct_class", ""),
                "reg_vec_holdout_f1": mh.get("reg_vec_holdout_f1", ""),
                "reg_vec_holdout_iou": mh.get("reg_vec_holdout_iou", ""),
                "reg_vec_holdout_precision": mh.get("reg_vec_holdout_precision", ""),
                "reg_vec_holdout_recall": mh.get("reg_vec_holdout_recall", ""),
                "reg_vec_holdout_bf1_1m": mh.get("reg_vec_holdout_bf1_1m", ""),
                "reg_vec_holdout_bf1_2m": mh.get("reg_vec_holdout_bf1_2m", ""),
                "reg_vec_n_polygons": mh.get("reg_vec_n_polygons", ""),
                "reg_raw_holdout_mae": mh.get("reg_raw_holdout_mae", ""),
                "reg_raw_holdout_rmse": mh.get("reg_raw_holdout_rmse", ""),
                "reg_raw_holdout_pr_auc": mh.get("reg_raw_holdout_pr_auc", ""),
                "n_predictions": len(preds),
                "predict_aois": ";".join(sorted({p.get("aoi", "") for p in preds if p.get("aoi")})),
            })


def _fmt4(v) -> str:
    n = _num(v)
    return "—" if n is None else f"{n:.4f}"


def write_md(rows: list[dict], out: Path, title_suffix: str = ""):
    hdr = "# Registry — Avaliação Holdout Real (20% Teste, 0% Treino)"
    if title_suffix:
        hdr += f" [{title_suffix}]"
    L = [hdr, "", f"Runs encontrados: **{len(rows)}**", ""]

    # Tabela 1: Segmentation Head no Holdout
    ranked_seg = []
    for r in rows:
        mh = _holdout_metrics(r)
        f1 = _num(mh.get("seg_holdout_f1"))
        if f1 is not None:
            ranked_seg.append((f1, r, mh))
    ranked_seg.sort(key=lambda t: -t[0])

    L += [
        "## 1. Segmentation Head (`pred_class.tif`) — Conjunto de Teste Holdout (20%)",
        "",
        "| Rank | Rede | Patch | Batch Ef. | Encoder (Init) | Seg Holdout F1 | Seg Holdout IoU | Seg P | Seg R | BF1@1m | % Cena | Path |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    if ranked_seg:
        for i, (f1, r, mh) in enumerate(ranked_seg, 1):
            c = _cfg(r)
            a = _arch(r)
            enc = a.get("encoder_backbone", "—")
            init = "ImageNet" if a.get("uses_imagenet_weights") else ("scratch" if enc != "—" else "—")
            cena = _num(mh.get("seg_scene_pct_class"))
            cena_s = "—" if cena is None else f"{cena:.2f}%"
            L.append(
                f"| {i} | {r.get('network','')} | {c.get('patch_size','—')} | "
                f"{c.get('effective_batch_size', c.get('batch_size_physical','—'))} | "
                f"`{enc}` ({init}) | **{_fmt4(f1)}** | {_fmt4(mh.get('seg_holdout_iou'))} | "
                f"{_fmt4(mh.get('seg_holdout_precision'))} | {_fmt4(mh.get('seg_holdout_recall'))} | "
                f"{_fmt4(mh.get('seg_holdout_bf1_1m'))} | {cena_s} | `{r.get('_rel','')}` |"
            )
    else:
        L.append("| — | _(rode `python scripts/phd-run/run.py eval` p/ popular métricas holdout)_ | — | — | — | — | — | — | — | — | — |")
    L.append("")

    # Tabela 2: Regression Head Pós-Processada / Vetorizada no Holdout
    ranked_reg = []
    for r in rows:
        mh = _holdout_metrics(r)
        f1 = _num(mh.get("reg_post_holdout_f1"))
        if f1 is not None:
            ranked_reg.append((f1, r, mh))
    ranked_reg.sort(key=lambda t: -t[0])

    L += [
        "## 2. Regression Head Pós-Processada & Vetorizada (`pred_reg_post_mask.tif` / `.gpkg`) — Conjunto de Teste Holdout (20%)",
        "",
        "| Rank | Rede | Patch | RegPost F1 | RegPost IoU | RegPost P | RegPost R | BF1@1m | Vec F1 | PR-AUC | MAE | % Cena | Path |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    if ranked_reg:
        for i, (f1, r, mh) in enumerate(ranked_reg, 1):
            c = _cfg(r)
            cena = _num(mh.get("reg_post_scene_pct_class"))
            cena_s = "—" if cena is None else f"{cena:.2f}%"
            L.append(
                f"| {i} | {r.get('network','')} | {c.get('patch_size','—')} | "
                f"**{_fmt4(f1)}** | {_fmt4(mh.get('reg_post_holdout_iou'))} | "
                f"{_fmt4(mh.get('reg_post_holdout_precision'))} | {_fmt4(mh.get('reg_post_holdout_recall'))} | "
                f"{_fmt4(mh.get('reg_post_holdout_bf1_1m'))} | {_fmt4(mh.get('reg_vec_holdout_f1'))} | "
                f"{_fmt4(mh.get('reg_raw_holdout_pr_auc'))} | {_fmt4(mh.get('reg_raw_holdout_mae'))} | "
                f"{cena_s} | `{r.get('_rel','')}` |"
            )
    else:
        L.append("| — | _(aguardando `post` + `eval` das predições)_ | — | — | — | — | — | — | — | — | — |")
    L.append("")

    out.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="PHD_RUN_ROOT")
    ap.add_argument("--exp-subdir", default=None,
                    help="Subpasta opcional sob experiments/ (ex.: igarss_20261230_163000)")
    ap.add_argument("--out-dir", default=None,
                    help="Pasta onde gravar summary.{csv,md} (default: <root>/reports)")
    ap.add_argument("--prefix", default="summary",
                    help="Prefixo dos arquivos gerados (default: summary -> summary.csv / summary.md)")
    a = ap.parse_args()
    root = Path(a.root)
    out_dir = Path(a.out_dir) if a.out_dir else (root / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect(root, exp_subdir=a.exp_subdir)
    csv_p = out_dir / f"{a.prefix}.csv"
    md_p = out_dir / f"{a.prefix}.md"
    write_csv(rows, csv_p)
    write_md(rows, md_p, title_suffix=(a.exp_subdir or ""))
    print(f"[OK] {len(rows)} run(s) -> {csv_p} , {md_p}")


if __name__ == "__main__":
    main()
