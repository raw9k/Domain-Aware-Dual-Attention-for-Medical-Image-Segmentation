import argparse
import json
from pathlib import Path

import numpy as np


def aggregate_fundus(runs_dir: Path, folds: list[str]) -> dict:
    per_fold = {}
    for f in folds:
        p = runs_dir / f / "test_results.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        tm = data["test_metrics"]
        per_fold[f] = {
            "source_domains": data["source_domains"],
            "best_epoch": data["best_epoch"],
            "best_val_dice": data["best_val_dice"],
            "oc_dice": tm["oc_dice"],
            "od_dice": tm["od_dice"],
            "mean_dice": tm["mean_dice"],
            "oc_asd": tm["oc_asd"],
            "od_asd": tm["od_asd"],
            "mean_asd": tm["mean_asd"],
            "oc_empty_preds": tm["oc_empty_preds"],
            "od_empty_preds": tm["od_empty_preds"],
            "pred_nesting_violation_images": tm.get("pred_nesting_violation_images", 0),
            "pred_nesting_violation_pixels": tm.get("pred_nesting_violation_pixels", 0),
            "total_train_time_sec": data["total_train_time_sec"],
            "peak_vram_mb": data["peak_vram_mb"],
        }

    metrics_keys = ["oc_dice", "od_dice", "mean_dice", "oc_asd", "od_asd", "mean_asd"]
    agg = {}
    for k in metrics_keys:
        vals = np.array([per_fold[f][k] for f in folds], dtype=np.float64)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std_ddof0": float(np.std(vals, ddof=0)),
            "std_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }

    summary = {
        "task": "fundus",
        "folds": folds,
        "per_fold": per_fold,
        "aggregate": agg,
        "total_runtime_sec": round(sum(per_fold[f]["total_train_time_sec"] for f in folds), 2),
        "max_peak_vram_mb": max(per_fold[f]["peak_vram_mb"] for f in folds),
    }
    out_path = runs_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return summary


def aggregate_prostate(runs_dir: Path, folds: list[str]) -> dict:
    per_fold = {}
    for f in folds:
        p = runs_dir / f / "test_results.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        tm = data["test_metrics"]
        per_fold[f] = {
            "source_domains": data["source_domains"],
            "best_epoch": data["best_epoch"],
            "best_val_dice": data["best_val_dice"],
            "slice_dice": tm["slice_dice"],
            "slice_asd": tm["slice_asd"],
            "case_dice": tm["case_dice"],
            "case_asd": tm["case_asd"],
            "empty_preds": tm["empty_preds"],
            "num_slices": tm["num_slices"],
            "num_cases": tm["num_cases"],
            "total_train_time_sec": data["total_train_time_sec"],
            "peak_vram_mb": data["peak_vram_mb"],
        }

    metrics_keys = ["slice_dice", "slice_asd", "case_dice", "case_asd"]
    agg = {}
    for k in metrics_keys:
        vals = np.array([per_fold[f][k] for f in folds], dtype=np.float64)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std_ddof0": float(np.std(vals, ddof=0)),
            "std_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }

    summary = {
        "task": "prostate",
        "folds": folds,
        "per_fold": per_fold,
        "aggregate": agg,
        "total_runtime_sec": round(sum(per_fold[f]["total_train_time_sec"] for f in folds), 2),
        "max_peak_vram_mb": max(per_fold[f]["peak_vram_mb"] for f in folds),
    }
    out_path = runs_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["fundus", "prostate"])
    p.add_argument("--runs-dir", required=True)
    args = p.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.task == "fundus":
        aggregate_fundus(runs_dir, ["F1", "F2", "F3", "F4"])
    else:
        aggregate_prostate(runs_dir, ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"])


if __name__ == "__main__":
    main()
