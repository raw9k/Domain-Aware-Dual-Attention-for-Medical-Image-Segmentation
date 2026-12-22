from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parents[2]
FUNDUS_ROOT = REPO_ROOT / "Data" / "Fundus-doFE" / "Fundus"
PROSTATE_ROOT = REPO_ROOT / "Data" / "Processed_data_nii"
OUT_DIR = REPO_ROOT / "manifests" / "visual_checks"


def contour_mask(binary_mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    eroded = ndimage.binary_erosion(binary_mask, iterations=thickness, border_value=0)
    return binary_mask & ~eroded


def make_fundus_overlay(domain_folder: str, partition: str, image_id: str, tag: str) -> Path:
    img_path = FUNDUS_ROOT / domain_folder / partition / "ROIs" / "image" / f"{image_id}.png"
    mask_path = FUNDUS_ROOT / domain_folder / partition / "ROIs" / "mask" / f"{image_id}.png"

    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    raw_mask = np.asarray(Image.open(mask_path))
    if raw_mask.ndim == 3:
        raw_mask = raw_mask[..., 0]

    oc = raw_mask == 0
    od = (raw_mask == 0) | (raw_mask == 128)
    bg = raw_mask == 255
    violation_px = oc & ndimage.binary_dilation(bg, structure=np.ones((3, 3)))

    overlay = rgb.copy()
    od_edge = contour_mask(od, thickness=3)
    oc_edge = contour_mask(oc, thickness=3)
    overlay[od_edge] = [0, 255, 128]   # Bright green-cyan for OD
    overlay[oc_edge] = [255, 230, 0]   # Bright yellow for OC
    if np.any(violation_px):
        viol_dil = ndimage.binary_dilation(violation_px, iterations=2)
        overlay[viol_dil] = [255, 0, 255]  # Magenta highlight for 0-adj-255 violation

    mask_vis = np.zeros_like(rgb)
    mask_vis[raw_mask == 128] = [0, 140, 255]  # Blue for OD rim
    mask_vis[raw_mask == 0] = [255, 220, 0]    # Yellow for OC
    if np.any(violation_px):
        mask_vis[ndimage.binary_dilation(violation_px, iterations=2)] = [255, 0, 255]

    panel = np.concatenate([rgb, overlay, mask_vis], axis=1)
    out_img = Image.fromarray(panel).resize((1500, 500), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(out_img)
    title = (
        f"{tag} | {domain_folder}/{partition}/{image_id} | "
        f"OC(yellow)={int(oc.sum())} px, OD(green)={int(od.sum())} px, "
        f"viol(magenta)={int(violation_px.sum())} px"
    )
    draw.rectangle([0, 0, 1500, 24], fill=(0, 0, 0))
    draw.text((8, 5), title, fill=(255, 255, 255))

    out_path = OUT_DIR / "fundus" / f"{tag}_{domain_folder}_{partition}_{image_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path)
    return out_path


def find_mask_path(domain_dir: Path, case_id: str) -> Path:
    for suffix in ("_segmentation.nii.gz", "_Segmentation.nii.gz"):
        p = domain_dir / f"{case_id}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Mask not found for {domain_dir}/{case_id}")


def make_prostate_overlay(domain: str, case_id: str) -> Path:
    d_dir = PROSTATE_ROOT / domain
    img_vol = nib.load(str(d_dir / f"{case_id}.nii.gz")).get_fdata()
    msk_vol = nib.load(str(find_mask_path(d_dir, case_id))).get_fdata()

    pos_slices = np.where(np.any(msk_vol > 0, axis=(0, 1)))[0]
    mid_z = int(pos_slices[len(pos_slices) // 2])

    sl_img = img_vol[:, :, mid_z].astype(np.float64)
    sl_msk = msk_vol[:, :, mid_z]

    p1, p99 = np.percentile(sl_img, [1, 99])
    denom = max(p99 - p1, 1e-6)
    norm = np.clip((sl_img - p1) / denom, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)

    whole = sl_msk > 0
    contour_panel = rgb.copy()
    contour_panel[contour_mask(whole, thickness=2)] = [0, 255, 0]  # Green whole-prostate contour
    if np.any(sl_msk == 1) and np.any(sl_msk == 2):
        contour_panel[contour_mask(sl_msk == 1, thickness=1)] = [0, 220, 255]  # Cyan label 1
        contour_panel[contour_mask(sl_msk == 2, thickness=1)] = [255, 80, 80]  # Red label 2

    blend = rgb.astype(np.float32)
    if np.any(sl_msk == 2) and not np.any(sl_msk == 1):
        # e.g., RUNMC Case18 (only label 2)
        blend[whole] = 0.65 * blend[whole] + 0.35 * np.array([255, 160, 0], dtype=np.float32)
    elif np.any(sl_msk == 1) and np.any(sl_msk == 2):
        m1 = sl_msk == 1
        m2 = sl_msk == 2
        blend[m1] = 0.65 * blend[m1] + 0.35 * np.array([0, 200, 255], dtype=np.float32)
        blend[m2] = 0.65 * blend[m2] + 0.35 * np.array([255, 80, 80], dtype=np.float32)
    else:
        blend[whole] = 0.65 * blend[whole] + 0.35 * np.array([0, 255, 100], dtype=np.float32)
    blend = np.clip(blend, 0, 255).astype(np.uint8)

    panel = np.concatenate([rgb, contour_panel, blend], axis=1)
    out_img = Image.fromarray(panel)
    draw = ImageDraw.Draw(out_img)
    uvals = [int(v) for v in np.unique(sl_msk)]
    title = f"{domain}/{case_id} | z={mid_z}/{img_vol.shape[2]} | slice_labels={uvals} | fg_px={int(whole.sum())}"
    draw.rectangle([0, 0, panel.shape[1], 22], fill=(0, 0, 0))
    draw.text((8, 4), title, fill=(255, 255, 255))

    out_path = OUT_DIR / "prostate" / f"{domain}_{case_id}_z{mid_z}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path)
    return out_path


def main():
    fundus_samples = [
        ("Domain1", "train", "gdrishtiGS_002", "F1_sample1"),
        ("Domain1", "test", "gdrishtiGS_001", "F1_sample2"),
        ("Domain2", "train", "G-1-L", "F2_sample1"),
        ("Domain2", "test", "G-2-R", "F2_sample2"),
        ("Domain3", "train", "g0003", "F3_sample1"),
        ("Domain3", "test", "g0001", "F3_sample2"),
        ("Domain3", "train", "g0018", "F3_violation1"),
        ("Domain3", "train", "n0271", "F3_violation2"),
        ("Domain4", "train", "V0001", "F4_sample1"),
        ("Domain4", "test", "V0002", "F4_sample2"),
    ]
    for args in fundus_samples:
        p = make_fundus_overlay(*args)
        print("Saved fundus check:", p.relative_to(REPO_ROOT))

    prostate_samples = [
        ("RUNMC", "Case00"),
        ("RUNMC", "Case01"),
        ("RUNMC", "Case15"),
        ("RUNMC", "Case18"),
        ("BIDMC", "Case00"),
        ("BIDMC", "Case06"),
        ("BMC", "Case00"),
        ("BMC", "Case05"),
        ("HK", "Case38"),
        ("HK", "Case42"),
        ("I2CVB", "Case00"),
        ("I2CVB", "Case09"),
        ("UCL", "Case01"),
        ("UCL", "Case26"),
    ]
    for dom, cid in prostate_samples:
        p = make_prostate_overlay(dom, cid)
        print("Saved prostate check:", p.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
