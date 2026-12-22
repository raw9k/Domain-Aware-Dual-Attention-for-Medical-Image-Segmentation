import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parents[2]
FUNDUS_ROOT = REPO_ROOT / "Data" / "Fundus-doFE" / "Fundus"
OUT_ROOT = REPO_ROOT / "data" / "processed" / "fundus"
MANIFEST_PATH = REPO_ROOT / "manifests" / "fundus_processed_manifest.csv"
SUMMARY_PATH = REPO_ROOT / "manifests" / "fundus_processed_summary.json"

DOMAIN_MAP = {
    "Domain1": ("F1", "Drishti-GS"),
    "Domain2": ("F2", "RIM-ONE-r3"),
    "Domain3": ("F3", "REFUGE training"),
    "Domain4": ("F4", "REFUGE validation"),
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
TARGET_SIZE = (256, 256)


def is_ignored(p: Path) -> bool:
    return p.name == ".DS_Store" or p.name.startswith("._")


def list_valid_images(folder: Path) -> dict[str, Path]:
    items = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and not is_ignored(p) and p.suffix.lower() in IMAGE_EXTS:
            items[p.stem] = p
    return items


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    empty_oc = []
    empty_od = []
    oc_outside_od = []
    oc_adj_bg = []
    non_finite_norm = []
    domain_counts = Counter()

    for domain_folder, (domain_id, dataset_name) in DOMAIN_MAP.items():
        for partition in ["train", "test"]:
            roi_img_dir = FUNDUS_ROOT / domain_folder / partition / "ROIs" / "image"
            roi_msk_dir = FUNDUS_ROOT / domain_folder / partition / "ROIs" / "mask"

            imgs = list_valid_images(roi_img_dir)
            masks = list_valid_images(roi_msk_dir)
            assert set(imgs.keys()) == set(masks.keys()), f"Mismatch in {domain_folder}/{partition}/ROIs"

            out_img_dir = OUT_ROOT / domain_id / partition / "images"
            out_msk_dir = OUT_ROOT / domain_id / partition / "masks"
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_msk_dir.mkdir(parents=True, exist_ok=True)

            for stem in sorted(imgs.keys()):
                # Load RGB image and resize bilinearly to 256x256
                with Image.open(imgs[stem]) as im:
                    rgb_800 = np.asarray(im.convert("RGB"), dtype=np.uint8)
                rgb_256 = cv2.resize(rgb_800, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
                assert rgb_256.shape == (256, 256, 3) and rgb_256.dtype == np.uint8

                # Verify per-image channel z-score normalization sanity
                rgb_f = rgb_256.astype(np.float32)
                ch_mean = rgb_f.mean(axis=(0, 1), keepdims=True)
                ch_std = rgb_f.std(axis=(0, 1), keepdims=True)
                rgb_norm = (rgb_f - ch_mean) / (ch_std + 1e-8)
                if not np.all(np.isfinite(rgb_norm)):
                    non_finite_norm.append(f"{domain_id}/{partition}/{stem}")

                # Load ROI mask (channel 0) and resize nearest-neighbor to 256x256
                with Image.open(masks[stem]) as mm:
                    m_800 = np.asarray(mm)
                if m_800.ndim == 3:
                    m_800 = m_800[..., 0]
                m_256 = cv2.resize(m_800.astype(np.uint8), TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
                assert set(np.unique(m_256).tolist()).issubset({0, 128, 255})

                oc = (m_256 == 0).astype(np.uint8)
                od = ((m_256 == 0) | (m_256 == 128)).astype(np.uint8)
                mask_2ch = np.stack([oc, od], axis=0)
                assert mask_2ch.shape == (2, 256, 256) and mask_2ch.dtype == np.uint8
                assert set(np.unique(mask_2ch).tolist()).issubset({0, 1})

                oc_px = int(oc.sum())
                od_px = int(od.sum())
                if oc_px == 0:
                    empty_oc.append(f"{domain_id}/{partition}/{stem}")
                if od_px == 0:
                    empty_od.append(f"{domain_id}/{partition}/{stem}")

                outside_px = int(np.sum((oc == 1) & (od == 0)))
                if outside_px > 0:
                    oc_outside_od.append((f"{domain_id}/{partition}/{stem}", outside_px))

                bg = od == 0
                adj_px = int(np.sum((oc == 1) & ndimage.binary_dilation(bg, structure=np.ones((3, 3)))))
                if adj_px > 0:
                    oc_adj_bg.append((f"{domain_id}/{partition}/{stem}", adj_px))

                out_img_path = out_img_dir / f"{stem}.png"
                out_msk_path = out_msk_dir / f"{stem}.npy"
                Image.fromarray(rgb_256).save(out_img_path)
                np.save(out_msk_path, mask_2ch)

                domain_counts[f"{domain_id}_{partition}"] += 1
                rows.append({
                    "domain": domain_id,
                    "dataset_name": dataset_name,
                    "partition": partition,
                    "image_id": stem,
                    "image_path": str(out_img_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "mask_path": str(out_msk_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "oc_pixels_256": oc_px,
                    "od_pixels_256": od_px,
                    "oc_adj_bg_pixels_256": adj_px,
                })

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_samples": len(rows),
        "counts_by_domain_partition": dict(domain_counts),
        "empty_oc_masks": empty_oc,
        "empty_od_masks": empty_od,
        "oc_outside_od": oc_outside_od,
        "oc_adjacent_to_bg_after_resize": oc_adj_bg,
        "non_finite_after_zscore": non_finite_norm,
        "image_interpolation": "cv2.INTER_LINEAR (800x800 -> 256x256)",
        "mask_interpolation": "cv2.INTER_NEAREST (800x800 -> 256x256)",
        "mask_encoding": "channel_0=OC(mask==0), channel_1=OD((mask==0)|(mask==128)), uint8 (2,256,256)",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    assert len(empty_oc) == 0, f"Empty OC masks: {empty_oc}"
    assert len(empty_od) == 0, f"Empty OD masks: {empty_od}"
    assert len(oc_outside_od) == 0, f"OC outside OD: {oc_outside_od}"
    assert len(non_finite_norm) == 0, f"Non-finite z-score: {non_finite_norm}"
    print(f"Processed {len(rows)} fundus samples. Summary written to {SUMMARY_PATH}")
    print(f"Post-resize OC-adj-BG cases ({len(oc_adj_bg)}): {oc_adj_bg}")


if __name__ == "__main__":
    main()
