import math
from collections import defaultdict

import numpy as np
from scipy import ndimage


SURFACE_STRUCTURE_2D = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def compute_dice(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Dice similarity coefficient between boolean/binary masks."""
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    if pred_sum == 0 and gt_sum == 0:
        return 1.0
    inter = int(np.logical_and(pred, gt).sum())
    return float((2.0 * inter + eps) / (pred_sum + gt_sum + eps))


def extract_surface_2d(mask_bin: np.ndarray) -> np.ndarray:
    """Extract 4-connected 2D boundary pixels; border_value=0 preserves image-edge contours."""
    mask = np.asarray(mask_bin, dtype=bool)
    if not np.any(mask):
        return mask
    eroded = ndimage.binary_erosion(mask, structure=SURFACE_STRUCTURE_2D, border_value=0)
    return np.logical_xor(mask, eroded)


def compute_asd_2d(pred_bin: np.ndarray, gt_bin: np.ndarray) -> tuple[float, bool]:
    """Compute symmetric 2D Average Surface Distance in pixels.

    Returns (asd_px, is_empty_mismatch). If both masks are empty, returns (0.0, False).
    If exactly one mask is empty, returns image diagonal math.hypot(H, W) as a finite penalty.
    """
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)
    pred_any = bool(np.any(pred))
    gt_any = bool(np.any(gt))

    if not pred_any and not gt_any:
        return 0.0, False
    if not pred_any or not gt_any:
        h, w = gt.shape
        return float(math.hypot(h, w)), True

    s_pred = extract_surface_2d(pred)
    s_gt = extract_surface_2d(gt)

    dt_gt = ndimage.distance_transform_edt(~s_gt)
    dt_pred = ndimage.distance_transform_edt(~s_pred)

    d_pred_to_gt = float(dt_gt[s_pred].mean())
    d_gt_to_pred = float(dt_pred[s_gt].mean())
    return 0.5 * (d_pred_to_gt + d_gt_to_pred), False


def evaluate_fundus_predictions(probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> dict:
    """Evaluate Fundus (N, 2, H, W) sigmoid probabilities (Ch0=OC, Ch1=OD)."""
    preds = probs >= threshold
    gts = targets >= 0.5

    oc_dices, od_dices = [], []
    oc_asds, od_asds = [], []
    oc_empty, od_empty = 0, 0

    for i in range(preds.shape[0]):
        oc_dices.append(compute_dice(preds[i, 0], gts[i, 0]))
        od_dices.append(compute_dice(preds[i, 1], gts[i, 1]))

        oc_a, oc_e = compute_asd_2d(preds[i, 0], gts[i, 0])
        od_a, od_e = compute_asd_2d(preds[i, 1], gts[i, 1])
        oc_asds.append(oc_a)
        od_asds.append(od_a)
        oc_empty += int(oc_e)
        od_empty += int(od_e)

    oc_dice = float(np.mean(oc_dices))
    od_dice = float(np.mean(od_dices))
    oc_asd = float(np.mean(oc_asds))
    od_asd = float(np.mean(od_asds))

    return {
        "num_samples": int(preds.shape[0]),
        "oc_dice": oc_dice,
        "od_dice": od_dice,
        "mean_dice": 0.5 * (oc_dice + od_dice),
        "oc_asd": oc_asd,
        "od_asd": od_asd,
        "mean_asd": 0.5 * (oc_asd + od_asd),
        "oc_empty_preds": oc_empty,
        "od_empty_preds": od_empty,
    }


def evaluate_prostate_predictions(
    probs: np.ndarray,
    targets: np.ndarray,
    case_ids: list[str],
    threshold: float = 0.5,
) -> dict:
    """Evaluate Prostate (N, 1, H, W) sigmoid probabilities at slice and case levels."""
    preds = (probs[:, 0] >= threshold)
    gts = (targets[:, 0] >= 0.5)

    slice_dices = []
    slice_asds = []
    empty_preds = 0
    case_groups = defaultdict(list)

    for i, cid in enumerate(case_ids):
        d = compute_dice(preds[i], gts[i])
        a, is_empty = compute_asd_2d(preds[i], gts[i])
        slice_dices.append(d)
        slice_asds.append(a)
        empty_preds += int(is_empty)
        case_groups[cid].append((preds[i], gts[i], a))

    case_dices = []
    case_asds = []
    for cid in sorted(case_groups.keys()):
        items = case_groups[cid]
        vol_pred = np.stack([x[0] for x in items], axis=0)
        vol_gt = np.stack([x[1] for x in items], axis=0)
        case_dices.append(compute_dice(vol_pred, vol_gt))
        case_asds.append(float(np.mean([x[2] for x in items])))

    return {
        "num_slices": int(preds.shape[0]),
        "num_cases": len(case_groups),
        "slice_dice": float(np.mean(slice_dices)),
        "slice_asd": float(np.mean(slice_asds)),
        "case_dice": float(np.mean(case_dices)),
        "case_asd": float(np.mean(case_asds)),
        "empty_preds": empty_preds,
    }
