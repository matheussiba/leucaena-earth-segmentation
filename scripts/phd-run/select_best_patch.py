"""
select_best_patch.py
====================
Seleciona automaticamente o melhor patch_size do Estagio 1 (01_patch_study)
com base em `evaluation_holdout.json` (prioridade: reg_post_holdout_f1;
fallback: seg_holdout_f1) e grava `selected_patch_size.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 6:
        raise SystemExit(
            "Uso: select_best_patch.py <exp_root> <aoi> <run_name> <fallback_px> <out_json> [px=expRel ...]"
        )
    exp_root = Path(sys.argv[1])
    aoi = sys.argv[2]
    run_name = sys.argv[3]
    fallback_px = int(sys.argv[4])
    out_json = Path(sys.argv[5])
    pairs = sys.argv[6:]

    ranking = []
    for item in pairs:
        if "=" not in item:
            continue
        px_s, exp_rel = item.split("=", 1)
        px = int(px_s)
        rd = exp_root / exp_rel / run_name
        eval_j = rd / "predictions" / aoi / "evaluation_holdout.json"
        score = None
        metric_used = None
        if eval_j.is_file():
            try:
                data = json.loads(eval_j.read_text(encoding="utf-8"))
                sm = data.get("summary_metrics_holdout") or {}
                if sm.get("reg_post_holdout_f1") is not None:
                    score = float(sm["reg_post_holdout_f1"])
                    metric_used = "reg_post_holdout_f1"
                elif sm.get("seg_holdout_f1") is not None:
                    score = float(sm["seg_holdout_f1"])
                    metric_used = "seg_holdout_f1"
            except Exception:
                pass
        ranking.append({
            "patch_size": px,
            "experiment": exp_rel,
            "score": score,
            "metric": metric_used,
        })

    valid = [r for r in ranking if r["score"] is not None]
    if valid:
        valid.sort(key=lambda r: (r["score"], -abs(r["patch_size"] - fallback_px)), reverse=True)
        winner = valid[0]["patch_size"]
        reason = f"best {valid[0]['metric']}={valid[0]['score']:.4f}"
    else:
        winner = fallback_px
        reason = "fallback (nenhuma metrica holdout disponivel)"

    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"selected_patch_size": winner, "reason": reason, "ranking": ranking}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(winner)


if __name__ == "__main__":
    main()
