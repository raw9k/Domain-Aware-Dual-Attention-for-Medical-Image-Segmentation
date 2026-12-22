import csv
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
PROSTATE_ROOT = REPO_ROOT / "Data" / "Processed_data_nii"
OUT_ROOT = REPO_ROOT / "data" / "processed" / "prostate"
MANIFEST_PATH = REPO_ROOT / "manifests" / "prostate_processed_manifest.csv"
SUMMARY_PATH = REPO_ROOT / "manifests" / "prostate_processed_summary.json"

DOMAINS = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]


def find_case_pairs(domain_dir: Path):
    imgs = {}
    masks = {}
    for p in sorted(domain_dir.iterdir()):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith("_segmentation.nii.gz"):
            cid = p.name[: -len("_segmentation.nii.gz")]
            masks[cid] = p
        elif low.endswith(".nii.gz"):
            cid = p.name[: -len(".nii.gz")]
            imgs[cid] = p
    assert set(imgs.keys()) == set(masks.keys()), f"Unpaired files in {domain_dir}"
    return [(cid, imgs[cid], masks[cid]) for cid in sorted(imgs.keys())]


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    domain_case_counts = Counter()
    domain_slice_counts = Counter()
    bad_shapes = []
    non_finite_slices = []
    bad_mask_vals = []
    empty_slices = []

    for domain in DOMAINS:
        pairs = find_case_pairs(PROSTATE_ROOT / domain)
        for cid, img_path, msk_path in pairs:
            domain_case_counts[domain] += 1
            vol = nib.load(str(img_path)).get_fdata(dtype=np.float32)
            msk_raw = nib.load(str(msk_path)).get_fdata(dtype=np.float32)

            assert vol.ndim == 3 and vol.shape[:2] == (384, 384), f"Unexpected shape {vol.shape} in {domain}/{cid}"
            assert vol.shape == msk_raw.shape, f"Shape mismatch {vol.shape} vs {msk_raw.shape} in {domain}/{cid}"

            # Per-volume z-score normalization
            vol_mean = float(vol.mean())
            vol_std = float(vol.std())
            vol_norm = ((vol - vol_mean) / (vol_std + 1e-8)).astype(np.float32)
            msk_bin = (msk_raw > 0).astype(np.uint8)

            pos_z = np.where(np.any(msk_bin > 0, axis=(0, 1)))[0]
            case_out_dir = OUT_ROOT / domain / cid
            case_out_dir.mkdir(parents=True, exist_ok=True)

            for z in pos_z.tolist():
                sl_img = vol_norm[:, :, z].copy()
                sl_msk = msk_bin[:, :, z].copy()

                if sl_img.shape != (384, 384) or sl_msk.shape != (384, 384):
                    bad_shapes.append((domain, cid, z, sl_img.shape, sl_msk.shape))
                if not np.all(np.isfinite(sl_img)):
                    non_finite_slices.append((domain, cid, z))
                uvals = set(np.unique(sl_msk).tolist())
                if not uvals.issubset({0, 1}):
                    bad_mask_vals.append((domain, cid, z, sorted(uvals)))
                fg_px = int(sl_msk.sum())
                if fg_px == 0:
                    empty_slices.append((domain, cid, z))

                img_out = case_out_dir / f"slice_{z:03d}_img.npy"
                msk_out = case_out_dir / f"slice_{z:03d}_mask.npy"
                np.save(img_out, sl_img)
                np.save(msk_out, sl_msk)

                domain_slice_counts[domain] += 1
                rows.append({
                    "domain": domain,
                    "case_id": cid,
                    "slice_idx": z,
                    "image_path": str(img_out.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "mask_path": str(msk_out.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "fg_pixels": fg_px,
                    "vol_mean_raw": round(vol_mean, 6),
                    "vol_std_raw": round(vol_std, 6),
                })

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_cases": sum(domain_case_counts.values()),
        "total_positive_slices": len(rows),
        "cases_by_domain": dict(domain_case_counts),
        "positive_slices_by_domain": dict(domain_slice_counts),
        "bad_shapes": bad_shapes,
        "non_finite_slices": non_finite_slices,
        "bad_mask_vals": bad_mask_vals,
        "empty_slices": empty_slices,
        "normalization": "per-volume z-score: (vol - vol.mean()) / (vol.std() + 1e-8), float32",
        "mask_binarization": "mask > 0 ({1, 2} -> 1), uint8",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    assert sum(domain_case_counts.values()) == 116
    assert len(rows) == 1867, f"Expected 1867 positive slices, got {len(rows)}"
    assert not bad_shapes and not non_finite_slices and not bad_mask_vals and not empty_slices
    print(f"Processed {sum(domain_case_counts.values())} cases and {len(rows)} positive slices.")


if __name__ == "__main__":
    main()
