import csv
import gzip
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
PROSTATE_ROOT = REPO_ROOT / "Data" / "Processed_data_nii"
MANIFEST_PATH = REPO_ROOT / "manifests" / "prostate_audit_manifest.csv"
SUMMARY_PATH = REPO_ROOT / "manifests" / "prostate_audit_summary.json"

DOMAINS = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]

NIFTI_DTYPES = {
    2: ("u1", "uint8"),
    4: ("i2", "int16"),
    8: ("i4", "int32"),
    16: ("f4", "float32"),
    64: ("f8", "float64"),
    256: ("i1", "int8"),
    512: ("u2", "uint16"),
    768: ("u4", "uint32"),
    1024: ("i8", "int64"),
    1280: ("u8", "uint64"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quat_to_mat(qb: float, qc: float, qd: float) -> np.ndarray:
    a_sq = 1.0 - (qb * qb + qc * qc + qd * qd)
    qa = math.sqrt(a_sq) if a_sq > 0.0 else 0.0
    return np.array([
        [qa * qa + qb * qb - qc * qc - qd * qd, 2 * (qb * qc - qa * qd), 2 * (qb * qd + qa * qc)],
        [2 * (qb * qc + qa * qd), qa * qa + qc * qc - qb * qb - qd * qd, 2 * (qc * qd - qa * qb)],
        [2 * (qb * qd - qa * qc), 2 * (qc * qd + qa * qb), qa * qa + qd * qd - qb * qb - qc * qc],
    ], dtype=np.float64)


def aff2axcodes(affine: np.ndarray) -> str:
    rzs = affine[:3, :3]
    u, _, vt = np.linalg.svd(rzs)
    r_ortho = u @ vt
    pos_labels = ["R", "A", "S"]
    neg_labels = ["L", "P", "I"]
    codes = []
    for j in range(3):
        col = r_ortho[:, j]
        idx = int(np.argmax(np.abs(col)))
        codes.append(pos_labels[idx] if col[idx] >= 0 else neg_labels[idx])
    return "".join(codes)


def read_nifti(path: Path):
    with gzip.open(path, "rb") as f:
        raw = f.read()

    if len(raw) < 348:
        raise ValueError(f"File too short for NIfTI-1 header: {len(raw)} bytes")

    sizeof_hdr_le = struct.unpack("<i", raw[0:4])[0]
    sizeof_hdr_be = struct.unpack(">i", raw[0:4])[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    elif sizeof_hdr_be == 348:
        endian = ">"
    else:
        raise ValueError(f"Invalid NIfTI-1 sizeof_hdr: le={sizeof_hdr_le}, be={sizeof_hdr_be}")

    magic = raw[344:348]
    dim = struct.unpack(endian + "8h", raw[40:56])
    ndim = dim[0]
    if ndim < 1 or ndim > 7:
        raise ValueError(f"Invalid ndim={ndim}")
    shape = tuple(int(x) for x in dim[1:1 + ndim])

    datatype, bitpix = struct.unpack(endian + "2h", raw[70:74])
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype code: {datatype}")
    np_code, dtype_name = NIFTI_DTYPES[datatype]

    pixdim = struct.unpack(endian + "8f", raw[76:108])
    vox_offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    scl_slope, scl_inter = struct.unpack(endian + "2f", raw[112:120])

    qform_code, sform_code = struct.unpack(endian + "2h", raw[252:256])
    qb, qc, qd, qx, qy, qz = struct.unpack(endian + "6f", raw[256:280])
    srow_x = struct.unpack(endian + "4f", raw[280:296])
    srow_y = struct.unpack(endian + "4f", raw[296:312])
    srow_z = struct.unpack(endian + "4f", raw[312:328])

    if sform_code > 0:
        affine = np.array([srow_x, srow_y, srow_z, (0.0, 0.0, 0.0, 1.0)], dtype=np.float64)
        affine_source = f"sform({sform_code})"
    elif qform_code > 0:
        r = quat_to_mat(qb, qc, qd)
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        zooms = np.array([pixdim[1], pixdim[2], qfac * pixdim[3]], dtype=np.float64)
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = r * zooms[None, :]
        affine[:3, 3] = [qx, qy, qz]
        affine_source = f"qform({qform_code})"
    else:
        affine = np.diag([pixdim[1], pixdim[2], pixdim[3], 1.0]).astype(np.float64)
        affine_source = "pixdim_fallback"

    num_voxels = int(np.prod(shape))
    expected_bytes = num_voxels * (bitpix // 8)
    data_bytes = raw[vox_offset:vox_offset + expected_bytes]
    if len(data_bytes) < expected_bytes:
        raise ValueError(f"Truncated voxel payload: got {len(data_bytes)}, expected {expected_bytes}")

    arr = np.frombuffer(data_bytes, dtype=np.dtype(endian + np_code)).reshape(shape, order="F")
    if not math.isnan(scl_slope) and scl_slope != 0.0:
        inter = 0.0 if math.isnan(scl_inter) else scl_inter
        if scl_slope != 1.0 or inter != 0.0:
            arr = arr.astype(np.float64) * scl_slope + inter

    return {
        "endian": endian,
        "magic": magic.decode("latin1", errors="replace").rstrip("\x00"),
        "shape": shape,
        "dtype": dtype_name,
        "bitpix": bitpix,
        "voxel_spacing": tuple(round(float(x), 6) for x in pixdim[1:4]),
        "scl_slope": None if math.isnan(scl_slope) else float(scl_slope),
        "scl_inter": None if math.isnan(scl_inter) else float(scl_inter),
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
        "affine_source": affine_source,
        "affine": affine,
        "orientation": aff2axcodes(affine),
        "data": arr,
    }


def main():
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = {
        "domains": {},
        "corrupt_files": [],
        "duplicate_case_ids_across_domains": {},
        "duplicate_image_hashes": {},
        "duplicate_mask_hashes": {},
        "unexpected_files": [],
    }

    case_id_domains = defaultdict(list)
    img_hash_map = defaultdict(list)
    mask_hash_map = defaultdict(list)

    for domain in DOMAINS:
        d_dir = PROSTATE_ROOT / domain
        all_files = sorted(p for p in d_dir.iterdir() if p.is_file())

        imgs = {}
        masks = {}
        mask_casing_anomalies = []
        for p in all_files:
            name = p.name
            lower_name = name.lower()
            if lower_name.endswith("_segmentation.nii.gz"):
                cid = name[: -len("_segmentation.nii.gz")]
                masks[cid] = p
                if not name.endswith("_segmentation.nii.gz"):
                    mask_casing_anomalies.append(name)
            elif lower_name.endswith(".nii.gz"):
                cid = name[: -len(".nii.gz")]
                imgs[cid] = p
            else:
                summary["unexpected_files"].append(str(p.relative_to(REPO_ROOT)))

        all_cases = sorted(set(imgs.keys()) | set(masks.keys()))
        missing_masks = sorted(set(imgs.keys()) - set(masks.keys()))
        missing_images = sorted(set(masks.keys()) - set(imgs.keys()))

        shapes = Counter()
        inplane_dims = Counter()
        orientations = Counter()
        spacings = Counter()
        img_dtypes = Counter()
        mask_dtypes = Counter()
        mask_unique_sets = Counter()
        total_slices_domain = 0
        pos_slices_domain = 0
        empty_mask_cases = []
        empty_img_cases = []
        shape_mismatches = []
        affine_mismatches = []
        spacing_mismatches = []
        non_contiguous_pos = []

        for cid in all_cases:
            case_id_domains[cid].append(domain)
            img_path = imgs.get(cid)
            mask_path = masks.get(cid)
            notes = []

            if img_path is None:
                notes.append("missing_image")
            if mask_path is None:
                notes.append("missing_mask")

            img_info = mask_info = None
            ihash = mhash = ""
            if img_path is not None:
                try:
                    ihash = sha256_file(img_path)
                    img_hash_map[ihash].append(str(img_path.relative_to(REPO_ROOT)))
                    img_info = read_nifti(img_path)
                except Exception as e:
                    notes.append(f"corrupt_image:{e}")
                    summary["corrupt_files"].append(str(img_path.relative_to(REPO_ROOT)))

            if mask_path is not None:
                try:
                    mhash = sha256_file(mask_path)
                    mask_hash_map[mhash].append(str(mask_path.relative_to(REPO_ROOT)))
                    mask_info = read_nifti(mask_path)
                except Exception as e:
                    notes.append(f"corrupt_mask:{e}")
                    summary["corrupt_files"].append(str(mask_path.relative_to(REPO_ROOT)))

            vol_shape = ""
            affine_str = ""
            orientation = ""
            spacing_str = ""
            idtype = ""
            imin = imax = imean = istd = ""
            m_unique_str = ""
            num_total_slices = ""
            num_pos_slices = ""
            pos_slice_indices = []

            if img_info is not None:
                vol_shape = str(img_info["shape"])
                shapes[vol_shape] += 1
                if len(img_info["shape"]) >= 2:
                    inplane_dims[f"{img_info['shape'][0]}x{img_info['shape'][1]}"] += 1
                orientations[img_info["orientation"]] += 1
                spacings[str(img_info["voxel_spacing"])] += 1
                img_dtypes[img_info["dtype"]] += 1

                affine_str = json.dumps(np.round(img_info["affine"], 6).tolist())
                orientation = img_info["orientation"]
                spacing_str = str(img_info["voxel_spacing"])
                idtype = img_info["dtype"]

                idata = img_info["data"].astype(np.float64)
                imin = round(float(np.min(idata)), 4)
                imax = round(float(np.max(idata)), 4)
                imean = round(float(np.mean(idata)), 4)
                istd = round(float(np.std(idata)), 4)
                if imin == imax:
                    notes.append(f"constant_image_volume(val={imin})")
                    empty_img_cases.append(cid)

            if mask_info is not None:
                if mask_path is not None and not mask_path.name.endswith("_segmentation.nii.gz"):
                    notes.append(f"mask_filename_casing({mask_path.name})")
                mask_dtypes[mask_info["dtype"]] += 1
                mdata = mask_info["data"]
                vals, counts = np.unique(mdata, return_counts=True)
                uvals = sorted(float(v) if float(v) != int(v) else int(v) for v in vals)
                m_unique_str = json.dumps(uvals)
                mask_unique_sets[m_unique_str] += 1
                val_counts = {str(float(v) if float(v) != int(v) else int(v)): int(c) for v, c in zip(vals, counts)}
                notes.append(f"mask_voxel_counts={json.dumps(val_counts)}")

                if mdata.ndim == 3:
                    num_total_slices = int(mdata.shape[2])
                    pos_mask = np.any(mdata > 0, axis=(0, 1))
                    pos_slice_indices = [int(i) for i in np.where(pos_mask)[0]]
                    num_pos_slices = len(pos_slice_indices)
                    total_slices_domain += num_total_slices
                    pos_slices_domain += num_pos_slices
                    if num_pos_slices == 0:
                        notes.append("empty_mask_volume")
                        empty_mask_cases.append(cid)
                    elif pos_slice_indices != list(range(pos_slice_indices[0], pos_slice_indices[-1] + 1)):
                        notes.append("non_contiguous_positive_slices")
                        non_contiguous_pos.append((cid, pos_slice_indices))
                else:
                    notes.append(f"unexpected_mask_ndim({mdata.ndim})")

            if img_info is not None and mask_info is not None:
                if img_info["shape"] != mask_info["shape"]:
                    notes.append(f"shape_mismatch(img={img_info['shape']},mask={mask_info['shape']})")
                    shape_mismatches.append((cid, img_info["shape"], mask_info["shape"]))
                aff_diff = img_info["affine"] - mask_info["affine"]
                max_aff_diff = float(np.max(np.abs(aff_diff)))
                if max_aff_diff > 1e-3:
                    rot_diff = float(np.max(np.abs(aff_diff[:3, :3])))
                    trans_diff = [round(float(x), 6) for x in aff_diff[:3, 3]]
                    notes.append(f"affine_mismatch(max_diff={max_aff_diff:.6f},rot_diff={rot_diff:.6f},trans_diff={trans_diff})")
                    affine_mismatches.append((cid, round(max_aff_diff, 6), round(rot_diff, 6), trans_diff))
                if img_info["voxel_spacing"] != mask_info["voxel_spacing"]:
                    notes.append(f"spacing_mismatch(img={img_info['voxel_spacing']},mask={mask_info['voxel_spacing']})")
                    spacing_mismatches.append((cid, img_info["voxel_spacing"], mask_info["voxel_spacing"]))

            rows.append({
                "domain": domain,
                "case_id": cid,
                "image_path": str(img_path.relative_to(REPO_ROOT)).replace("\\", "/") if img_path else "",
                "mask_path": str(mask_path.relative_to(REPO_ROOT)).replace("\\", "/") if mask_path else "",
                "volume_shape": vol_shape,
                "affine": affine_str,
                "affine_source": img_info["affine_source"] if img_info else "",
                "orientation": orientation,
                "voxel_spacing": spacing_str,
                "image_dtype": idtype,
                "mask_dtype": mask_info["dtype"] if mask_info else "",
                "image_min": imin,
                "image_max": imax,
                "image_mean": imean,
                "image_std": istd,
                "mask_unique_values": m_unique_str,
                "num_total_slices": num_total_slices,
                "num_positive_slices": num_pos_slices,
                "positive_slice_range": f"{pos_slice_indices[0]}..{pos_slice_indices[-1]}" if pos_slice_indices else "",
                "image_sha256": ihash,
                "mask_sha256": mhash,
                "provenance_status": "provisional_unverified",
                "notes": "; ".join(notes),
            })

        summary["domains"][domain] = {
            "num_cases": len(all_cases),
            "num_images": len(imgs),
            "num_masks": len(masks),
            "case_ids": all_cases,
            "missing_masks": missing_masks,
            "missing_images": missing_images,
            "mask_casing_anomalies": mask_casing_anomalies,
            "volume_shapes": dict(shapes),
            "inplane_dims": dict(inplane_dims),
            "orientations": dict(orientations),
            "voxel_spacings": dict(spacings),
            "image_dtypes": dict(img_dtypes),
            "mask_dtypes": dict(mask_dtypes),
            "mask_unique_value_sets": dict(mask_unique_sets),
            "total_axial_slices": total_slices_domain,
            "total_positive_slices": pos_slices_domain,
            "positive_slice_ratio": round(pos_slices_domain / total_slices_domain, 4) if total_slices_domain else 0.0,
            "empty_mask_cases": empty_mask_cases,
            "empty_img_cases": empty_img_cases,
            "shape_mismatches": shape_mismatches,
            "affine_mismatches": affine_mismatches,
            "spacing_mismatches": spacing_mismatches,
            "non_contiguous_positive_slices": non_contiguous_pos,
        }

    summary["duplicate_case_ids_across_domains"] = {
        cid: doms for cid, doms in sorted(case_id_domains.items()) if len(doms) > 1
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
