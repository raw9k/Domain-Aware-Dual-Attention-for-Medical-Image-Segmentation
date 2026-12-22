"""Generate Phase 9 dissertation figures at 300 DPI from existing Phase 7 checkpoints.

Read-only with respect to datasets and Phase 7 checkpoints. Does not train models
or compute parameter counts / inference latency benchmarks.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from sklearn.manifold import TSNE
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.metrics import compute_asd_2d, compute_dice
from src.models import DomainAwareDualAttentionNet


FIGURES_DIR = REPO_ROOT / "figures"
FUNDUS_FOLDS = ["F1", "F2", "F3", "F4"]
FUNDUS_NAMES = {
    "F1": "F1 (Drishti-GS)",
    "F2": "F2 (RIM-ONE-r3)",
    "F3": "F3 (REFUGE train)",
    "F4": "F4 (REFUGE val)",
}
PROSTATE_FOLDS = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def load_model(task: str, fold: str, device: torch.device) -> tuple[DomainAwareDualAttentionNet, list[str]]:
    run_dir = REPO_ROOT / "runs" / "phase7_lodo" / task / fold
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    ds = (
        FundusLODODataset(fold, split="test", augment=False)
        if task == "fundus"
        else ProstateLODODataset(fold, split="test", augment=False)
    )
    out_channels = 2 if task == "fundus" else 1
    model = DomainAwareDualAttentionNet(
        num_domains=len(ds.source_domains),
        out_channels=out_channels,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ds.source_domains


@torch.no_grad()
def predict_fold(task: str, fold: str, device: torch.device) -> dict:
    model, _ = load_model(task, fold, device)
    ds = (
        FundusLODODataset(fold, split="test", augment=False)
        if task == "fundus"
        else ProstateLODODataset(fold, split="test", augment=False)
    )
    batch_size = 8 if task == "fundus" else 4
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    coarse_probs, final_probs, gts = [], [], []
    for batch in loader:
        imgs = batch[0].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(imgs, domain_labels=None, mode="full", update_dkb=False)
        coarse_probs.append(torch.sigmoid(out["coarse_logits"]).float().cpu().numpy())
        final_probs.append(torch.sigmoid(out["final_logits"]).float().cpu().numpy())
        gts.append(batch[1].numpy())

    c_np = np.concatenate(coarse_probs, axis=0)
    f_np = np.concatenate(final_probs, axis=0)
    g_np = np.concatenate(gts, axis=0)

    records = []
    for idx, item in enumerate(ds.samples):
        if task == "fundus":
            oc_d = compute_dice(f_np[idx, 0] >= 0.5, g_np[idx, 0] >= 0.5)
            od_d = compute_dice(f_np[idx, 1] >= 0.5, g_np[idx, 1] >= 0.5)
            oc_a, _ = compute_asd_2d(f_np[idx, 0] >= 0.5, g_np[idx, 0] >= 0.5)
            od_a, _ = compute_asd_2d(f_np[idx, 1] >= 0.5, g_np[idx, 1] >= 0.5)
            c_oc_d = compute_dice(c_np[idx, 0] >= 0.5, g_np[idx, 0] >= 0.5)
            c_od_d = compute_dice(c_np[idx, 1] >= 0.5, g_np[idx, 1] >= 0.5)
            records.append(
                {
                    "idx": idx,
                    "sample_id": f"{item['domain']}_{item['image_id']}",
                    "image_path": REPO_ROOT / item["image_path"],
                    "mean_dice": 0.5 * (oc_d + od_d),
                    "oc_dice": oc_d,
                    "od_dice": od_d,
                    "mean_asd": 0.5 * (oc_a + od_a),
                    "coarse_mean_dice": 0.5 * (c_oc_d + c_od_d),
                    "ia_gain": 0.5 * (oc_d + od_d) - 0.5 * (c_oc_d + c_od_d),
                    "coarse_prob": c_np[idx],
                    "final_prob": f_np[idx],
                    "gt": g_np[idx],
                }
            )
        else:
            f_d = compute_dice(f_np[idx, 0] >= 0.5, g_np[idx, 0] >= 0.5)
            f_a, _ = compute_asd_2d(f_np[idx, 0] >= 0.5, g_np[idx, 0] >= 0.5)
            c_d = compute_dice(c_np[idx, 0] >= 0.5, g_np[idx, 0] >= 0.5)
            records.append(
                {
                    "idx": idx,
                    "sample_id": f"{item['case_id']} z={int(item['slice_idx'])}",
                    "case_id": item["case_id"],
                    "slice_idx": int(item["slice_idx"]),
                    "image_path": REPO_ROOT / item["image_path"],
                    "dice": f_d,
                    "asd": f_a,
                    "coarse_dice": c_d,
                    "ia_gain": f_d - c_d,
                    "coarse_prob": c_np[idx, 0],
                    "final_prob": f_np[idx, 0],
                    "gt": g_np[idx, 0],
                }
            )
    return {"fold": fold, "records": records}


def load_display_fundus(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_display_prostate(npy_path: Path) -> np.ndarray:
    arr = np.load(npy_path).astype(np.float32)
    p1, p99 = np.percentile(arr, [1.0, 99.0])
    if p99 - p1 < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - p1) / (p99 - p1), 0.0, 1.0)


def draw_contour(ax, mask_bin: np.ndarray, color: str, linestyle: str = "-", linewidth: float = 1.6):
    if np.any(mask_bin):
        ax.contour(
            mask_bin.astype(np.float32),
            levels=[0.5],
            colors=[color],
            linestyles=[linestyle],
            linewidths=[linewidth],
        )


def compute_crop_box(masks: list[np.ndarray], h: int, w: int, min_size: int = 160, pad: int = 36) -> tuple[int, int, int, int]:
    union = np.zeros((h, w), dtype=bool)
    for m in masks:
        union |= (m >= 0.5)
    if not np.any(union):
        cy, cx = h // 2, w // 2
        half = min_size // 2
        return max(0, cy - half), min(h, cy + half), max(0, cx - half), min(w, cx + half)
    ys, xs = np.where(union)
    y0, y1 = int(ys.min()) - pad, int(ys.max()) + pad
    x0, x1 = int(xs.min()) - pad, int(xs.max()) + pad
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    side = max(min_size, y1 - y0, x1 - x0)
    half = side // 2
    y0 = max(0, min(h - side, cy - half))
    x0 = max(0, min(w - side, cx - half))
    return y0, min(h, y0 + side), x0, min(w, x0 + side)


def generate_qualitative_overlays(fundus_preds: dict, prostate_preds: dict) -> Path:
    fig = plt.figure(figsize=(14.5, 11.8))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.05], hspace=0.22)

    # Top block: 4 Fundus domains
    gs_top = gs_outer[0].subgridspec(1, 4, wspace=0.06)
    axes_f = [fig.add_subplot(gs_top[0, col]) for col in range(4)]
    for col, fold in enumerate(FUNDUS_FOLDS):
        ax = axes_f[col]
        recs = sorted(fundus_preds[fold]["records"], key=lambda r: r["mean_dice"])
        rec = recs[len(recs) // 2]
        img = load_display_fundus(rec["image_path"])
        ax.imshow(img)
        draw_contour(ax, rec["gt"][1] >= 0.5, "#FF2D2D", "--", 1.7)
        draw_contour(ax, rec["gt"][0] >= 0.5, "#FFD60A", "--", 1.7)
        draw_contour(ax, rec["final_prob"][1] >= 0.5, "#1E90FF", "-", 1.7)
        draw_contour(ax, rec["final_prob"][0] >= 0.5, "#00E676", "-", 1.7)
        ax.set_title(
            f"{FUNDUS_NAMES[fold]} | {rec['sample_id']}\n"
            f"OC Dice: {rec['oc_dice']*100:.1f}% | OD Dice: {rec['od_dice']*100:.1f}%",
            fontsize=8.5,
            pad=5,
        )
        ax.axis("off")

    fig.text(
        0.5,
        0.965,
        "Retinal Fundus LODO — Representative Median Unseen Test Predictions",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )

    fundus_legend = [
        Line2D([0], [0], color="#FF2D2D", lw=1.8, ls="--", label="GT Optic Disc"),
        Line2D([0], [0], color="#FFD60A", lw=1.8, ls="--", label="GT Optic Cup"),
        Line2D([0], [0], color="#1E90FF", lw=1.8, ls="-", label="Pred Optic Disc"),
        Line2D([0], [0], color="#00E676", lw=1.8, ls="-", label="Pred Optic Cup"),
    ]
    fig.legend(
        handles=fundus_legend,
        loc="center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.655),
    )

    # Bottom block: 6 Prostate domains (2x3)
    gs_bot = gs_outer[1].subgridspec(2, 3, wspace=0.06, hspace=0.22)
    for idx, fold in enumerate(PROSTATE_FOLDS):
        r_idx, c_idx = divmod(idx, 3)
        ax = fig.add_subplot(gs_bot[r_idx, c_idx])
        recs = sorted(prostate_preds[fold]["records"], key=lambda r: r["dice"])
        rec = recs[len(recs) // 2]
        img = load_display_prostate(rec["image_path"])
        ax.imshow(img, cmap="gray")
        draw_contour(ax, rec["gt"] >= 0.5, "#FF2D2D", "--", 1.8)
        draw_contour(ax, rec["final_prob"] >= 0.5, "#00E676", "-", 1.8)
        ax.set_title(
            f"{fold} | {rec['sample_id']}\n"
            f"Dice: {rec['dice']*100:.1f}% | ASD: {rec['asd']:.2f} px",
            fontsize=8.8,
            pad=5,
        )
        ax.axis("off")

    fig.text(
        0.5,
        0.605,
        "Prostate MRI LODO — Representative Median Unseen Test Predictions",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )

    prostate_legend = [
        Line2D([0], [0], color="#FF2D2D", lw=1.9, ls="--", label="Ground Truth Contour"),
        Line2D([0], [0], color="#00E676", lw=1.9, ls="-", label="Full Model Prediction Contour"),
    ]
    fig.legend(
        handles=prostate_legend,
        loc="lower center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.015),
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.055)
    out_path = FIGURES_DIR / "qualitative_overlays.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_ia_refinement(fundus_preds: dict, prostate_preds: dict) -> Path:
    # Select 2 Fundus and 2 Prostate test cases with largest positive IA improvement
    f1_top = max(fundus_preds["F1"]["records"], key=lambda r: r["ia_gain"])
    f4_top = max(fundus_preds["F4"]["records"], key=lambda r: r["ia_gain"])
    hk_top = max(prostate_preds["HK"]["records"], key=lambda r: r["ia_gain"])
    runmc_top = max(prostate_preds["RUNMC"]["records"], key=lambda r: r["ia_gain"])

    rows = [
        ("fundus", "F1", f1_top),
        ("fundus", "F4", f4_top),
        ("prostate", "HK", hk_top),
        ("prostate", "RUNMC", runmc_top),
    ]

    fig, axes = plt.subplots(4, 5, figsize=(15.0, 12.2))
    col_titles = [
        "Input + Ground Truth",
        "Coarse Prob (Pre-IA)",
        "Final Prob (Post-IA)",
        "Coarse Pred vs GT (ROI)",
        "Final Pred vs GT (ROI)",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight="bold", pad=8)

    for r_idx, (task, fold, rec) in enumerate(rows):
        if task == "fundus":
            img = load_display_fundus(rec["image_path"])
            h, w, _ = img.shape
            gt_oc, gt_od = rec["gt"][0] >= 0.5, rec["gt"][1] >= 0.5
            c_oc, c_od = rec["coarse_prob"][0] >= 0.5, rec["coarse_prob"][1] >= 0.5
            f_oc, f_od = rec["final_prob"][0] >= 0.5, rec["final_prob"][1] >= 0.5
            y0, y1, x0, x1 = compute_crop_box([gt_od, c_od, f_od], h, w, min_size=150, pad=28)

            # Col 0: Input + GT
            axes[r_idx, 0].imshow(img)
            draw_contour(axes[r_idx, 0], gt_od, "#FF2D2D", "--", 1.6)
            draw_contour(axes[r_idx, 0], gt_oc, "#FFD60A", "--", 1.6)
            axes[r_idx, 0].set_ylabel(
                f"{fold} ({rec['sample_id']})\nΔMean: +{rec['ia_gain']*100:.2f}%",
                fontsize=8.5,
                fontweight="bold",
            )

            # Col 1 & 2: Coarse and Final OC probabilities (ROI)
            im1 = axes[r_idx, 1].imshow(rec["coarse_prob"][0, y0:y1, x0:x1], cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r_idx, 2].imshow(rec["final_prob"][0, y0:y1, x0:x1], cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r_idx, 1].text(4, 14, "OC Prob", color="white", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.55, pad=1.5))
            axes[r_idx, 2].text(4, 14, "OC Prob", color="white", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.55, pad=1.5))

            # Col 3: Coarse vs GT (ROI)
            axes[r_idx, 3].imshow(img[y0:y1, x0:x1])
            draw_contour(axes[r_idx, 3], gt_od[y0:y1, x0:x1], "#FF2D2D", "--", 1.6)
            draw_contour(axes[r_idx, 3], gt_oc[y0:y1, x0:x1], "#FFD60A", "--", 1.6)
            draw_contour(axes[r_idx, 3], c_od[y0:y1, x0:x1], "#1E90FF", "-", 1.6)
            draw_contour(axes[r_idx, 3], c_oc[y0:y1, x0:x1], "#00E676", "-", 1.6)
            axes[r_idx, 3].text(
                4, 14, f"Coarse: {rec['coarse_mean_dice']*100:.2f}%",
                color="white", fontsize=8, bbox=dict(facecolor="black", alpha=0.65, pad=2),
            )

            # Col 4: Final vs GT (ROI)
            axes[r_idx, 4].imshow(img[y0:y1, x0:x1])
            draw_contour(axes[r_idx, 4], gt_od[y0:y1, x0:x1], "#FF2D2D", "--", 1.6)
            draw_contour(axes[r_idx, 4], gt_oc[y0:y1, x0:x1], "#FFD60A", "--", 1.6)
            draw_contour(axes[r_idx, 4], f_od[y0:y1, x0:x1], "#1E90FF", "-", 1.6)
            draw_contour(axes[r_idx, 4], f_oc[y0:y1, x0:x1], "#00E676", "-", 1.6)
            axes[r_idx, 4].text(
                4, 14, f"Final: {rec['mean_dice']*100:.2f}% (+{rec['ia_gain']*100:.2f}%)",
                color="#90FF90", fontsize=8, bbox=dict(facecolor="black", alpha=0.65, pad=2),
            )
        else:
            img = load_display_prostate(rec["image_path"])
            h, w = img.shape
            gt = rec["gt"] >= 0.5
            c_bin = rec["coarse_prob"] >= 0.5
            f_bin = rec["final_prob"] >= 0.5
            y0, y1, x0, x1 = compute_crop_box([gt, c_bin, f_bin], h, w, min_size=160, pad=36)

            axes[r_idx, 0].imshow(img, cmap="gray")
            draw_contour(axes[r_idx, 0], gt, "#FF2D2D", "--", 1.8)
            axes[r_idx, 0].set_ylabel(
                f"{fold} ({rec['sample_id']})\nΔDice: +{rec['ia_gain']*100:.2f}%",
                fontsize=8.5,
                fontweight="bold",
            )

            axes[r_idx, 1].imshow(rec["coarse_prob"][y0:y1, x0:x1], cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r_idx, 2].imshow(rec["final_prob"][y0:y1, x0:x1], cmap="inferno", vmin=0.0, vmax=1.0)

            axes[r_idx, 3].imshow(img[y0:y1, x0:x1], cmap="gray")
            draw_contour(axes[r_idx, 3], gt[y0:y1, x0:x1], "#FF2D2D", "--", 1.8)
            draw_contour(axes[r_idx, 3], c_bin[y0:y1, x0:x1], "#1E90FF", "-", 1.8)
            axes[r_idx, 3].text(
                4, 14, f"Coarse: {rec['coarse_dice']*100:.2f}%",
                color="white", fontsize=8, bbox=dict(facecolor="black", alpha=0.65, pad=2),
            )

            axes[r_idx, 4].imshow(img[y0:y1, x0:x1], cmap="gray")
            draw_contour(axes[r_idx, 4], gt[y0:y1, x0:x1], "#FF2D2D", "--", 1.8)
            draw_contour(axes[r_idx, 4], f_bin[y0:y1, x0:x1], "#00E676", "-", 1.8)
            axes[r_idx, 4].text(
                4, 14, f"Final: {rec['dice']*100:.2f}% (+{rec['ia_gain']*100:.2f}%)",
                color="#90FF90", fontsize=8, bbox=dict(facecolor="black", alpha=0.65, pad=2),
            )

        for col in range(5):
            axes[r_idx, col].set_xticks([])
            axes[r_idx, col].set_yticks([])

    legend_items = [
        Line2D([0], [0], color="#FF2D2D", lw=1.8, ls="--", label="GT (OD / Prostate)"),
        Line2D([0], [0], color="#FFD60A", lw=1.8, ls="--", label="GT (Fundus OC)"),
        Line2D([0], [0], color="#1E90FF", lw=1.8, ls="-", label="Pred (OD / Coarse Prostate)"),
        Line2D([0], [0], color="#00E676", lw=1.8, ls="-", label="Pred (OC / Final Prostate)"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=4, bbox_to_anchor=(0.48, 0.01), frameon=True)
    cbar_ax = fig.add_axes([0.935, 0.14, 0.015, 0.72])
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    fig.colorbar(sm, cax=cbar_ax, label="Predicted Foreground Probability")

    fig.suptitle(
        "Intrinsic Attention Boundary & Region Refinement (Zero-Training Coarse vs. Final Logits)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.92, top=0.92, bottom=0.06, wspace=0.08, hspace=0.14)
    out_path = FIGURES_DIR / "ia_refinement.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


@torch.no_grad()
def extract_tsne_features(task: str, target_fold: str, domains: list[str], device: torch.device):
    model, _ = load_model(task, target_fold, device)
    raw_feats, mod_feats, domain_tags = [], [], []

    ds_target = (
        FundusLODODataset(target_fold, split="test", augment=False)
        if task == "fundus"
        else ProstateLODODataset(target_fold, split="test", augment=False)
    )
    ds_source = (
        FundusLODODataset(target_fold, split="val", augment=False)
        if task == "fundus"
        else ProstateLODODataset(target_fold, split="train", augment=False)
    )

    for dom in domains:
        if dom == target_fold:
            ds = ds_target
            if task == "fundus":
                indices = list(range(len(ds)))
            else:
                step = max(1, len(ds) // 40)
                indices = list(range(0, len(ds), step))[:40]
        else:
            ds = ds_source
            dom_indices = [i for i, item in enumerate(ds.samples) if item["domain"] == dom]
            max_n = 50 if task == "fundus" else 40
            if len(dom_indices) > max_n:
                sel = np.linspace(0, len(dom_indices) - 1, max_n, dtype=int)
                indices = [dom_indices[i] for i in sel]
            else:
                indices = dom_indices
        assert len(indices) > 0, f"No t-SNE samples found for {task}/{dom}"
        print(f"t-SNE [{task}/{target_fold}] {dom}: {len(indices)} samples")

        sub = torch.utils.data.Subset(ds, indices)
        loader = DataLoader(sub, batch_size=8, shuffle=False, num_workers=0)
        for batch in loader:
            imgs = batch[0].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                c1, c2, c3, c4 = model.backbone.encode(imgs)
                diff_bank = model.dkb(c1, c4, domain_labels=None, update=False)
                c4_mod, _ = model.ea([c1, c2, c3, c4], diff_bank)
                raw_gap = c4.mean(dim=(2, 3))
                mod_gap = c4_mod.mean(dim=(2, 3))
            raw_feats.append(raw_gap.float().cpu().numpy())
            mod_feats.append(mod_gap.float().cpu().numpy())
            domain_tags.extend([dom] * imgs.shape[0])

    x_raw = np.concatenate(raw_feats, axis=0)
    x_mod = np.concatenate(mod_feats, axis=0)
    tsne_raw = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(x_raw)
    tsne_mod = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(x_mod)
    return tsne_raw, tsne_mod, np.array(domain_tags)


def generate_tsne_figure(device: torch.device) -> Path:
    f_raw, f_mod, f_tags = extract_tsne_features("fundus", "F1", FUNDUS_FOLDS, device)
    p_raw, p_mod, p_tags = extract_tsne_features("prostate", "BIDMC", PROSTATE_FOLDS, device)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.0))

    f_colors = {"F1": "#E41A1C", "F2": "#377EB8", "F3": "#4DAF4A", "F4": "#984EA3"}
    f_markers = {"F1": "*", "F2": "o", "F3": "^", "F4": "s"}
    for col, (coords, title) in enumerate(
        [
            (f_raw, "Fundus — Raw Backbone c4 (F1 Fold Model)"),
            (f_mod, "Fundus — EA-Modulated F_hat (F1 Fold Model)"),
        ]
    ):
        ax = axes[0, col]
        for dom in FUNDUS_FOLDS:
            mask = f_tags == dom
            sz = 95 if dom == "F1" else 42
            label = f"{FUNDUS_NAMES[dom]} {'[Unseen Target]' if dom == 'F1' else '[Source Val]'} (n={mask.sum()})"
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=f_colors[dom],
                marker=f_markers[dom],
                s=sz,
                alpha=0.85,
                edgecolors="black" if dom == "F1" else "white",
                linewidths=0.6,
                label=label,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("t-SNE Dimension 1")
        ax.set_ylabel("t-SNE Dimension 2")
        ax.grid(alpha=0.25, linestyle="--")
    axes[0, 1].legend(loc="best", frameon=True, fontsize=7.8)

    p_colors = {
        "BIDMC": "#E41A1C",
        "BMC": "#377EB8",
        "HK": "#4DAF4A",
        "I2CVB": "#984EA3",
        "RUNMC": "#FF7F00",
        "UCL": "#A65628",
    }
    p_markers = {"BIDMC": "*", "BMC": "o", "HK": "^", "I2CVB": "s", "RUNMC": "D", "UCL": "v"}
    for col, (coords, title) in enumerate(
        [
            (p_raw, "Prostate — Raw Backbone c4 (BIDMC Fold Model)"),
            (p_mod, "Prostate — EA-Modulated F_hat (BIDMC Fold Model)"),
        ]
    ):
        ax = axes[1, col]
        for dom in PROSTATE_FOLDS:
            mask = p_tags == dom
            sz = 95 if dom == "BIDMC" else 42
            label = f"{dom} {'[Unseen Target]' if dom == 'BIDMC' else '[Source]'} (n={mask.sum()})"
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=p_colors[dom],
                marker=p_markers[dom],
                s=sz,
                alpha=0.85,
                edgecolors="black" if dom == "BIDMC" else "white",
                linewidths=0.6,
                label=label,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("t-SNE Dimension 1")
        ax.set_ylabel("t-SNE Dimension 2")
        ax.grid(alpha=0.25, linestyle="--")
    axes[1, 1].legend(loc="best", frameon=True, fontsize=7.8)

    fig.suptitle(
        "t-SNE Feature Distribution: Raw Encoder c4 vs. Extrinsic Attention Output F_hat",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = FIGURES_DIR / "tsne_features.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_failure_cases(fundus_preds: dict, prostate_preds: dict) -> Path:
    def find_rec(recs: list[dict], target_id: str) -> dict:
        for r in recs:
            if r["sample_id"] == target_id:
                return r
        raise KeyError(f"Sample {target_id} not found")

    cases = [
        ("fundus", "F2", find_rec(fundus_preds["F2"]["records"], "F2_S-8-R"), "Severe Contrast Shift (Empty OC Pred)"),
        ("fundus", "F1", find_rec(fundus_preds["F1"]["records"], "F1_ndrishtiGS_096"), "Severe OC Over-Segmentation"),
        ("prostate", "BIDMC", find_rec(prostate_preds["BIDMC"]["records"], "Case02 z=17"), "Missed Apex/Base Slice (Empty Pred)"),
        ("prostate", "BIDMC", find_rec(prostate_preds["BIDMC"]["records"], "Case00 z=36"), "False-Positive Slice Hallucination"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10.2))
    for idx, (task, fold, rec, note) in enumerate(cases):
        ax = axes[idx // 2, idx % 2]
        if task == "fundus":
            img = load_display_fundus(rec["image_path"])
            ax.imshow(img)
            draw_contour(ax, rec["gt"][1] >= 0.5, "#FF2D2D", "--", 1.9)
            draw_contour(ax, rec["gt"][0] >= 0.5, "#FFD60A", "--", 1.9)
            draw_contour(ax, rec["final_prob"][1] >= 0.5, "#1E90FF", "-", 1.9)
            draw_contour(ax, rec["final_prob"][0] >= 0.5, "#00E676", "-", 1.9)
            ax.set_title(
                f"({chr(97+idx)}) {fold} | {rec['sample_id']} — {note}\n"
                f"OC Dice: {rec['oc_dice']*100:.1f}% | OD Dice: {rec['od_dice']*100:.1f}% | Mean ASD: {rec['mean_asd']:.1f} px",
                fontsize=9.2,
            )
        else:
            img = load_display_prostate(rec["image_path"])
            ax.imshow(img, cmap="gray")
            draw_contour(ax, rec["gt"] >= 0.5, "#FF2D2D", "--", 2.0)
            draw_contour(ax, rec["final_prob"] >= 0.5, "#00E676", "-", 2.0)
            ax.set_title(
                f"({chr(97+idx)}) {fold} | {rec['sample_id']} — {note}\n"
                f"Dice: {rec['dice']*100:.1f}% | ASD: {rec['asd']:.2f} px",
                fontsize=9.2,
            )
        ax.axis("off")

    legend_items = [
        Line2D([0], [0], color="#FF2D2D", lw=1.9, ls="--", label="GT (OD / Prostate)"),
        Line2D([0], [0], color="#FFD60A", lw=1.9, ls="--", label="GT (Fundus OC)"),
        Line2D([0], [0], color="#1E90FF", lw=1.9, ls="-", label="Pred OD"),
        Line2D([0], [0], color="#00E676", lw=1.9, ls="-", label="Pred (OC / Prostate)"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), frameon=True)
    fig.suptitle(
        "Unseen Target Failure Modes Across Fundus and Prostate LODO Folds",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.955])
    out_path = FIGURES_DIR / "failure_cases.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating Phase 9 figures on device: {device}")

    fundus_preds = {fold: predict_fold("fundus", fold, device) for fold in FUNDUS_FOLDS}
    prostate_preds = {fold: predict_fold("prostate", fold, device) for fold in PROSTATE_FOLDS}

    p1 = generate_qualitative_overlays(fundus_preds, prostate_preds)
    print(f"Saved: {p1}")
    p2 = generate_ia_refinement(fundus_preds, prostate_preds)
    print(f"Saved: {p2}")
    p3 = generate_tsne_figure(device)
    print(f"Saved: {p3}")
    p4 = generate_failure_cases(fundus_preds, prostate_preds)
    print(f"Saved: {p4}")


if __name__ == "__main__":
    main()
