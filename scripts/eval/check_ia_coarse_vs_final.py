import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.metrics import compute_dice, evaluate_fundus_predictions, evaluate_prostate_predictions
from src.models import DomainAwareDualAttentionNet


FUNDUS_FOLDS = ["F1", "F2", "F3", "F4"]
PROSTATE_FOLDS = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]


@torch.no_grad()
def eval_fold_coarse_vs_final(task: str, fold: str, device: torch.device) -> dict:
    run_dir = REPO_ROOT / "runs" / "phase7_lodo" / task / fold
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    saved_test = json.loads((run_dir / "test_results.json").read_text(encoding="utf-8"))["test_metrics"]

    if task == "fundus":
        ds = FundusLODODataset(fold, split="test", augment=False)
        batch_size = 8
        out_channels = 2
    else:
        ds = ProstateLODODataset(fold, split="test", augment=False)
        batch_size = 4
        out_channels = 1

    num_domains = len(ds.source_domains)
    model = DomainAwareDualAttentionNet(
        num_domains=num_domains,
        out_channels=out_channels,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    coarse_probs, final_probs, targets, ids, slice_ids = [], [], [], [], []

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        masks = batch[1]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(images, domain_labels=None, mode="full", update_dkb=False)
        coarse_probs.append(torch.sigmoid(out["coarse_logits"]).float().cpu().numpy())
        final_probs.append(torch.sigmoid(out["final_logits"]).float().cpu().numpy())
        targets.append(masks.numpy())
        ids.extend(list(batch[3]))
        if task == "prostate":
            slice_ids.extend([int(x) for x in batch[4]])

    c_np = np.concatenate(coarse_probs, axis=0)
    f_np = np.concatenate(final_probs, axis=0)
    t_np = np.concatenate(targets, axis=0)

    if task == "fundus":
        m_coarse = evaluate_fundus_predictions(c_np, t_np, threshold=0.5)
        m_final = evaluate_fundus_predictions(f_np, t_np, threshold=0.5)
        assert abs(m_final["mean_dice"] - saved_test["mean_dice"]) < 1e-5, (
            f"Mismatch on {task}/{fold}: {m_final['mean_dice']} vs {saved_test['mean_dice']}"
        )
        deltas = {
            "oc_dice_delta": m_final["oc_dice"] - m_coarse["oc_dice"],
            "od_dice_delta": m_final["od_dice"] - m_coarse["od_dice"],
            "mean_dice_delta": m_final["mean_dice"] - m_coarse["mean_dice"],
            "oc_asd_delta": m_final["oc_asd"] - m_coarse["oc_asd"],
            "od_asd_delta": m_final["od_asd"] - m_coarse["od_asd"],
            "mean_asd_delta": m_final["mean_asd"] - m_coarse["mean_asd"],
        }
        # Find top IA-improved samples for visualization
        gts = t_np >= 0.5
        c_bin, f_bin = c_np >= 0.5, f_np >= 0.5
        sample_gains = []
        for i, sid in enumerate(ids):
            c_mean = 0.5 * (compute_dice(c_bin[i, 0], gts[i, 0]) + compute_dice(c_bin[i, 1], gts[i, 1]))
            f_mean = 0.5 * (compute_dice(f_bin[i, 0], gts[i, 0]) + compute_dice(f_bin[i, 1], gts[i, 1]))
            sample_gains.append({"sample_id": sid, "coarse_dice": round(c_mean, 6), "final_dice": round(f_mean, 6), "gain": round(f_mean - c_mean, 6)})
        sample_gains.sort(key=lambda x: x["gain"], reverse=True)
        top_improved = sample_gains[:5]
    else:
        m_coarse = evaluate_prostate_predictions(c_np, t_np, ids, threshold=0.5)
        m_final = evaluate_prostate_predictions(f_np, t_np, ids, threshold=0.5)
        assert abs(m_final["case_dice"] - saved_test["case_dice"]) < 1e-5, (
            f"Mismatch on {task}/{fold}: {m_final['case_dice']} vs {saved_test['case_dice']}"
        )
        deltas = {
            "case_dice_delta": m_final["case_dice"] - m_coarse["case_dice"],
            "slice_dice_delta": m_final["slice_dice"] - m_coarse["slice_dice"],
            "case_asd_delta": m_final["case_asd"] - m_coarse["case_asd"],
            "slice_asd_delta": m_final["slice_asd"] - m_coarse["slice_asd"],
        }
        gts = t_np[:, 0] >= 0.5
        c_bin, f_bin = c_np[:, 0] >= 0.5, f_np[:, 0] >= 0.5
        sample_gains = []
        for i, (cid, z) in enumerate(zip(ids, slice_ids)):
            c_d = compute_dice(c_bin[i], gts[i])
            f_d = compute_dice(f_bin[i], gts[i])
            sample_gains.append({"case_id": cid, "slice_idx": z, "coarse_dice": round(c_d, 6), "final_dice": round(f_d, 6), "gain": round(f_d - c_d, 6)})
        sample_gains.sort(key=lambda x: x["gain"], reverse=True)
        top_improved = sample_gains[:5]

    return {
        "coarse": m_coarse,
        "final": m_final,
        "delta": deltas,
        "top_ia_improved": top_improved,
    }


def summarize(per_fold: dict, folds: list[str], metric_keys: list[str]) -> dict:
    agg = {}
    for section in ("coarse", "final"):
        agg[section] = {}
        for k in metric_keys:
            vals = np.array([per_fold[f][section][k] for f in folds], dtype=np.float64)
            agg[section][k] = {"mean": float(np.mean(vals)), "std_ddof0": float(np.std(vals, ddof=0))}
    agg["delta"] = {
        k: float(agg["final"][k]["mean"] - agg["coarse"][k]["mean"]) for k in metric_keys
    }
    return agg


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fundus_per_fold = {}
    for f in FUNDUS_FOLDS:
        fundus_per_fold[f] = eval_fold_coarse_vs_final("fundus", f, device)
        d = fundus_per_fold[f]["delta"]
        print(
            f"[Fundus {f}] OC Dice delta={d['oc_dice_delta']:+.4f}, OD Dice delta={d['od_dice_delta']:+.4f}, "
            f"Mean ASD delta={d['mean_asd_delta']:+.4f}",
            flush=True,
        )

    prostate_per_fold = {}
    for f in PROSTATE_FOLDS:
        prostate_per_fold[f] = eval_fold_coarse_vs_final("prostate", f, device)
        d = prostate_per_fold[f]["delta"]
        print(
            f"[Prostate {f}] Case Dice delta={d['case_dice_delta']:+.4f}, Slice Dice delta={d['slice_dice_delta']:+.4f}, "
            f"Case ASD delta={d['case_asd_delta']:+.4f}",
            flush=True,
        )

    out = {
        "fundus": {
            "per_fold": fundus_per_fold,
            "aggregate": summarize(
                fundus_per_fold, FUNDUS_FOLDS, ["oc_dice", "od_dice", "mean_dice", "oc_asd", "od_asd", "mean_asd"]
            ),
        },
        "prostate": {
            "per_fold": prostate_per_fold,
            "aggregate": summarize(
                prostate_per_fold, PROSTATE_FOLDS, ["case_dice", "slice_dice", "case_asd", "slice_asd"]
            ),
        },
    }
    out_path = REPO_ROOT / "runs" / "phase7_lodo" / "ia_coarse_vs_final.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
