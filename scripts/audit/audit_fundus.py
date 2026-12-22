import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parents[2]
FUNDUS_ROOT = REPO_ROOT / "Data" / "Fundus-doFE" / "Fundus"
MANIFEST_PATH = REPO_ROOT / "manifests" / "fundus_audit_manifest.csv"
SUMMARY_PATH = REPO_ROOT / "manifests" / "fundus_audit_summary.json"

DOMAIN_MAP = {
    "Domain1": ("F1", "Drishti-GS"),
    "Domain2": ("F2", "RIM-ONE-r3"),
    "Domain3": ("F3", "REFUGE training"),
    "Domain4": ("F4", "REFUGE validation"),
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_ignored_file(path: Path) -> bool:
    name = path.name
    return name == ".DS_Store" or name.startswith("._")


def extract_patient_id(domain_folder: str, stem: str) -> str:
    if domain_folder == "Domain2":
        m = re.match(r"^([A-Za-z]+-\d+)-(L|R)$", stem)
        if m:
            return m.group(1)
    return ""


def inspect_image(path: Path, need_array: bool = False):
    with Image.open(path) as img:
        img.load()
        width, height = img.size
        mode = img.mode
        channels = len(img.getbands())
        arr = np.asarray(img) if need_array else None
    return width, height, mode, channels, arr


def fast_unique_counts(gray: np.ndarray):
    if gray.dtype == np.uint8:
        bc = np.bincount(gray.ravel(), minlength=256)
        vals = np.nonzero(bc)[0]
        return vals, bc[vals]
    return np.unique(gray, return_counts=True)


def analyze_mask_semantics(arr: np.ndarray):
    notes = []
    if arr.ndim == 3:
        channels_equal = bool(
            np.all(arr[..., 0] == arr[..., 1]) and np.all(arr[..., 0] == arr[..., 2])
        )
        if channels_equal:
            notes.append(f"mask_3ch_identical_rgb(shape={arr.shape})")
        else:
            notes.append(f"mask_3ch_NON_identical_rgb(shape={arr.shape})")
        gray = arr[..., 0]
    else:
        gray = arr

    vals, counts = fast_unique_counts(gray)
    total = gray.size
    val_ratios = {int(v): round(float(c) / total, 6) for v, c in zip(vals, counts)}

    h, w = gray.shape
    border_vals = set(np.unique(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
    border_vals = {int(v) for v in border_vals}

    bg_candidate = max(val_ratios.items(), key=lambda kv: kv[1])[0]
    fg_vals = [v for v in vals.tolist() if int(v) != bg_candidate]

    if len(fg_vals) == 0:
        nesting_status = "empty_foreground"
    elif len(fg_vals) == 1:
        nesting_status = "single_foreground_value"
    elif len(fg_vals) == 2:
        v_sorted = sorted(fg_vals, key=lambda v: val_ratios[int(v)])
        v_small, v_large = int(v_sorted[0]), int(v_sorted[1])
        fg_any = gray != bg_candidate
        ys, xs = np.where(fg_any)
        y0, y1 = max(0, int(ys.min()) - 1), min(h, int(ys.max()) + 2)
        x0, x1 = max(0, int(xs.min()) - 1), min(w, int(xs.max()) + 2)
        sub = gray[y0:y1, x0:x1]
        small_mask = sub == v_small
        bg_mask = sub == bg_candidate
        dilated_bg = ndimage.binary_dilation(bg_mask, structure=np.ones((3, 3)))
        adj_count = int(np.sum(small_mask & dilated_bg))
        union_filled = ndimage.binary_fill_holes(sub != bg_candidate)
        outside_filled = int(np.sum(small_mask & ~union_filled))
        if adj_count > 0 or outside_filled > 0:
            nesting_status = f"violation(small={v_small}_adj_bg={adj_count}_px)"
        else:
            nesting_status = f"strict_nested(small={v_small}_inside_{v_large}_excl_bg={bg_candidate})"
    else:
        nesting_status = f"unexpected_num_values({len(vals)})"

    return {
        "unique_values": [int(v) for v in vals.tolist()],
        "value_ratios": val_ratios,
        "border_values": sorted(border_vals),
        "nesting_status": nesting_status,
        "notes": notes,
    }


def list_dir_files(dir_path: Path):
    valid = {}
    ignored = []
    other = []
    if not dir_path.exists():
        return valid, ignored, other
    for p in sorted(dir_path.iterdir()):
        if not p.is_file():
            other.append(str(p.relative_to(REPO_ROOT)))
            continue
        if is_ignored_file(p):
            ignored.append(str(p.relative_to(REPO_ROOT)))
            continue
        if p.suffix.lower() in IMAGE_EXTS:
            if p.stem in valid:
                other.append(f"duplicate_stem:{p.relative_to(REPO_ROOT)}")
            valid[p.stem] = p
        else:
            other.append(str(p.relative_to(REPO_ROOT)))
    return valid, ignored, other


def process_pair(task):
    domain_folder, domain_id, dataset_name, asset_type, partition, stem, img_path_str, mask_path_str = task
    img_path = Path(img_path_str) if img_path_str else None
    mask_path = Path(mask_path_str) if mask_path_str else None
    notes = []
    corrupt = []
    pair_status = "ok"
    if img_path is None:
        pair_status = "missing_image"
        notes.append("missing_image")
    if mask_path is None:
        pair_status = "missing_mask"
        notes.append("missing_mask")

    iw = ih = ic = imode = ihash = ""
    if img_path is not None:
        try:
            iw, ih, imode, ic, _ = inspect_image(img_path, need_array=False)
            ihash = sha256_file(img_path)
        except Exception as e:
            pair_status = "corrupt_image"
            notes.append(f"corrupt_image:{e}")
            corrupt.append(str(img_path.relative_to(REPO_ROOT)))

    mw = mh = mmode = mhash = ""
    mc = ""
    m_unique_str = ""
    val_ratios_str = ""
    nesting_status = ""
    sem = None
    if mask_path is not None:
        try:
            mw, mh, mmode, mc, marr = inspect_image(mask_path, need_array=True)
            mhash = sha256_file(mask_path)
            sem = analyze_mask_semantics(marr)
            m_unique_str = json.dumps(sem["unique_values"])
            val_ratios_str = json.dumps(sem["value_ratios"])
            nesting_status = sem["nesting_status"]
            notes.extend(sem["notes"])
        except Exception as e:
            pair_status = "corrupt_mask"
            notes.append(f"corrupt_mask:{e}")
            corrupt.append(str(mask_path.relative_to(REPO_ROOT)))

    dim_mismatch = None
    if iw != "" and mw != "" and (iw != mw or ih != mh):
        notes.append(f"dim_mismatch(img={ih}x{iw},mask={mh}x{mw})")
        dim_mismatch = (stem, f"{ih}x{iw}", f"{mh}x{mw}")

    row = {
        "domain": domain_id,
        "dataset_name": dataset_name,
        "asset_type": asset_type,
        "partition": partition,
        "image_id": stem,
        "patient_id": extract_patient_id(domain_folder, stem),
        "image_path": str(img_path.relative_to(REPO_ROOT)).replace("\\", "/") if img_path else "",
        "mask_path": str(mask_path.relative_to(REPO_ROOT)).replace("\\", "/") if mask_path else "",
        "image_width": iw,
        "image_height": ih,
        "image_channels": ic,
        "image_mode": imode,
        "mask_width": mw,
        "mask_height": mh,
        "mask_mode": mmode,
        "mask_unique_values": m_unique_str,
        "mask_value_area_ratios": val_ratios_str,
        "nesting_status": nesting_status,
        "pair_status": pair_status,
        "image_sha256": ihash,
        "mask_sha256": mhash,
        "source_release": "Fundus-doFE (local provisional)",
        "provenance_status": "provisional_unverified",
        "notes": "; ".join(notes),
    }
    return {
        "row": row,
        "mc": mc,
        "sem": sem,
        "corrupt": corrupt,
        "dim_mismatch": dim_mismatch,
    }


def main():
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    summary = {
        "domains": {},
        "ignored_files": [],
        "other_files": [],
        "corrupt_files": [],
        "duplicate_image_hashes": {},
        "duplicate_mask_hashes": {},
        "file_list_checks": {},
    }

    img_hash_map = defaultdict(list)
    mask_hash_map = defaultdict(list)

    with ProcessPoolExecutor(max_workers=8) as pool:
        for domain_folder, (domain_id, dataset_name) in DOMAIN_MAP.items():
            d_root = FUNDUS_ROOT / domain_folder
            d_summary = {
                "domain_id": domain_id,
                "dataset_name": dataset_name,
                "subsets": {},
            }

            for partition in ["train", "test"]:
                for asset_type, sub_rel in [("original", Path(partition)), ("roi", Path(partition) / "ROIs")]:
                    subset_key = f"{partition}_{asset_type}"
                    img_dir = d_root / sub_rel / "image"
                    mask_dir = d_root / sub_rel / "mask"

                    imgs, img_ignored, img_other = list_dir_files(img_dir)
                    masks, mask_ignored, mask_other = list_dir_files(mask_dir)
                    summary["ignored_files"].extend(img_ignored + mask_ignored)
                    summary["other_files"].extend(img_other + mask_other)

                    all_stems = sorted(set(imgs.keys()) | set(masks.keys()))
                    missing_masks = sorted(set(imgs.keys()) - set(masks.keys()))
                    missing_images = sorted(set(masks.keys()) - set(imgs.keys()))

                    img_exts = Counter(p.suffix.lower() for p in imgs.values())
                    mask_exts = Counter(p.suffix.lower() for p in masks.values())
                    img_dims = Counter()
                    mask_dims = Counter()
                    img_channels = Counter()
                    mask_modes = Counter()
                    unique_val_sets = Counter()
                    nesting_counts = Counter()
                    dim_mismatches = []
                    val_area_accum = defaultdict(list)
                    border_val_counts = Counter()

                    tasks = [
                        (
                            domain_folder,
                            domain_id,
                            dataset_name,
                            asset_type,
                            partition,
                            stem,
                            str(imgs[stem]) if stem in imgs else "",
                            str(masks[stem]) if stem in masks else "",
                        )
                        for stem in all_stems
                    ]

                    for res in pool.map(process_pair, tasks, chunksize=8):
                        r = res["row"]
                        rows.append(r)
                        summary["corrupt_files"].extend(res["corrupt"])
                        if res["dim_mismatch"] is not None:
                            dim_mismatches.append(res["dim_mismatch"])
                        if r["image_sha256"]:
                            img_hash_map[r["image_sha256"]].append(r["image_path"])
                            img_dims[f"{r['image_height']}x{r['image_width']}"] += 1
                            img_channels[f"{r['image_mode']}({r['image_channels']}ch)"] += 1
                        if r["mask_sha256"]:
                            mask_hash_map[r["mask_sha256"]].append(r["mask_path"])
                            mask_dims[f"{r['mask_height']}x{r['mask_width']}"] += 1
                            mask_modes[f"{r['mask_mode']}({res['mc']}ch)"] += 1
                        sem = res["sem"]
                        if sem is not None:
                            unique_val_sets[r["mask_unique_values"]] += 1
                            nesting_counts[sem["nesting_status"]] += 1
                            for v, ratio in sem["value_ratios"].items():
                                val_area_accum[v].append(ratio)
                            for bv in sem["border_values"]:
                                border_val_counts[bv] += 1

                    d_summary["subsets"][subset_key] = {
                        "num_images": len(imgs),
                        "num_masks": len(masks),
                        "missing_masks": missing_masks,
                        "missing_images": missing_images,
                        "image_extensions": dict(img_exts),
                        "mask_extensions": dict(mask_exts),
                        "image_dimensions_HxW": dict(img_dims),
                        "mask_dimensions_HxW": dict(mask_dims),
                        "image_modes": dict(img_channels),
                        "mask_modes": dict(mask_modes),
                        "mask_unique_value_sets": dict(unique_val_sets),
                        "mean_value_area_ratios": {
                            str(k): round(float(np.mean(v)), 6) for k, v in sorted(val_area_accum.items())
                        },
                        "border_touch_counts": {str(k): v for k, v in sorted(border_val_counts.items())},
                        "nesting_counts": dict(nesting_counts),
                        "dimension_mismatches": dim_mismatches,
                    }
                    print(f"[{domain_folder} {subset_key}] {len(all_stems)} items done", flush=True)

            for partition in ["train", "test"]:
                orig_stems = {
                    r["image_id"] for r in rows
                    if r["domain"] == domain_id and r["partition"] == partition and r["asset_type"] == "original"
                }
                roi_stems = {
                    r["image_id"] for r in rows
                    if r["domain"] == domain_id and r["partition"] == partition and r["asset_type"] == "roi"
                }
                d_summary[f"{partition}_orig_minus_roi"] = sorted(orig_stems - roi_stems)
                d_summary[f"{partition}_roi_minus_orig"] = sorted(roi_stems - orig_stems)

            summary["domains"][domain_folder] = d_summary

    d2_train_list = FUNDUS_ROOT / "Domain2" / "train" / "train_file_list.txt"
    d2_test_list = FUNDUS_ROOT / "Domain2" / "test_file_list.txt"
    for label, lp, part in [("train_file_list", d2_train_list, "train"), ("test_file_list", d2_test_list, "test")]:
        if lp.exists():
            listed = [Path(line.strip()).stem for line in lp.read_text(encoding="utf-8").splitlines() if line.strip()]
            actual = sorted(
                r["image_id"] for r in rows
                if r["domain"] == "F2" and r["partition"] == part and r["asset_type"] == "original"
            )
            summary["file_list_checks"][label] = {
                "listed_count": len(listed),
                "actual_count": len(actual),
                "listed_minus_actual": sorted(set(listed) - set(actual)),
                "actual_minus_listed": sorted(set(actual) - set(listed)),
            }

    summary["duplicate_image_hashes"] = {k: v for k, v in img_hash_map.items() if len(v) > 1}
    summary["duplicate_mask_hashes"] = {k: v for k, v in mask_hash_map.items() if len(v) > 1}

    fieldnames = list(rows[0].keys()) if rows else []
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")
    print(f"Wrote summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
