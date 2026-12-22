# Dataset Documentation and Audit Plan

## General rules
- Local data are provisional working sources until provenance is verified.
- Never overwrite original data.
- Keep raw, audited, and preprocessed data in separate locations.
- Record file hashes where practical.
- Store exact image/case IDs in manifests.
- Do not infer provenance from folder names alone.
- All split logic must be documented and reproducible.

## 1. Fundus datasets

### Domains
| Domain ID (project label) | Dataset | Locally observed case count |
|---|---|---:|
| F1 | Drishti-GS | 101 |
| F2 | RIM-ONE-r3 | 159 |
| F3 | REFUGE training | 400 |
| F4 | REFUGE validation | 400 |

These counts are observations from the supplied local folders, not independently verified release counts.

### Previously observed local partitions
| Domain | Local train | Local test |
|---|---:|---:|
| Drishti-GS | 50 | 51 |
| RIM-ONE-r3 | 99 | 60 |
| REFUGE training | 320 | 80 |
| REFUGE validation | 320 | 80 |

Treat these as observed local folder partitions only. Verify filenames, patient identity, and whether these partitions match the paper's cited DoFE protocol before using them.

### Fundus preprocessing decision (Updated 2026-12-01 — Phase 1 resolution)
- Use the supplied `ROIs/` (`800×800` DoFE crops) and resize images (bilinear/bicubic) and masks (nearest-neighbor) to `256×256` (user-confirmed deviation from original Decision 2, as no local U-Net cropper/weights exist and `ROIs/` match original foreground masks 1:1).
- Filter out macOS metadata clutter (`.DS_Store`, `._*`).
- Apply per-image channel z-score normalization during data loading/evaluation.
- Keep resized outputs as derived data under `data/processed/fundus/`; do not modify originals.
- LODO partition rule: follow local DoFE `train`/`test` partitions — Source `train` for training, Source `test` for source-only validation, and Held-out Target `test` for final test evaluation (zero target leakage).

### Fundus mask audit (Verified in Phase 1)
All 1,060 original and 1,060 ROI masks contain pixel values `[0, 128, 255]` (with ROI masks stored as 3 identical RGB channels).
Approved mapping (confirmed by area ratios and enclosure in 1,058/1,060 masks, verified visually in Phase 2):
- Background: `255`
- Target channel 0 (`OC`): `mask == 0`
- Target channel 1 (`OD`): `(mask == 0) | (mask == 128)`
- Independent sigmoid/BCE.
- Two `F3` (`REFUGE training`) `train` masks (`g0018`, `n0271`) exhibit cup-adjacent-to-background nesting violations (`0` adjacent to `255` at 316 px and 128 px). Keep both as-is without alteration and log them transparently.

## 2. Prostate MRI datasets

### Domains and previously observed case counts
| Domain | Locally observed cases |
|---|---:|
| BIDMC | 12 |
| BMC | 30 |
| HK | 12 |
| I2CVB | 19 |
| RUNMC | 30 |
| UCL | 13 |

Counts are provisional local observations pending provenance and completeness checks.

### Preprocessing decision (Updated 2026-12-01 — Phase 1 resolution)
Use supplied preprocessed NIfTI data (`116` cases, `384×384` in-plane, `LPS`, `float32`) with:
- Case-insensitive `_segmentation.nii.gz` / `_Segmentation.nii.gz` handling (required for `BMC`).
- Whole-prostate mask binarization `mask > 0` (`{1, 2} -> 1`) across all 6 domains (`BMC` has `[0, 1, 2]`; `RUNMC` has `[0, 1, 2]` in 29 cases and `[0, 2]` in `Case18`).
- Visual slice-overlay verification of `RUNMC` (which has header translation offsets of `1.77–2.01` mm between image and mask) and sample cases from the other 5 domains to confirm voxel-grid `(i, j, k)` alignment.
- Per-volume z-score normalization `(vol - vol.mean()) / (vol.std() + 1e-8)` (`float32`).
- Extraction of all prostate-containing axial slices (`mask[:, :, z].sum() > 0`; `1,867` total positive slices).
- Composite key `(domain, case_id)` in all manifests and split files because `Case00`–`Case29` repeat across sites.

### Target-domain split
For each prostate LODO fold:
- Source domains: all prostate-containing slices from the 5 source domains used for training.
- Held-out target domain: split by patient/case using `seed = 42` and `round(0.2 * N)` validation cases (`BIDMC: 2/10`, `BMC: 6/24`, `HK: 2/10`, `I2CVB: 4/15`, `RUNMC: 6/24`, `UCL: 3/10`).
- Validation: metrics and checkpoint selection only; no gradients and no DKB updates.
- Test: untouched until final evaluation.

Save exact case IDs and slice paths in `manifests/splits/prostate_lodo_splits.json`. Never split slices from one patient across validation and test.

## 3. Required audit manifests

### Fundus manifest fields
- `domain`
- `dataset_name`
- `image_id`
- `image_path`
- `mask_path`
- `image_width`
- `image_height`
- `image_channels`
- `mask_width`
- `mask_height`
- `mask_unique_values`
- `partition`
- `patient_id` (if available)
- `source_release`
- `provenance_status`
- `notes`

### Prostate manifest fields
- `domain`
- `case_id`
- `image_path`
- `mask_path`
- `volume_shape`
- `affine`
- `orientation`
- `voxel_spacing`
- `image_dtype`
- `mask_unique_values`
- `num_positive_slices`
- `provenance_status`
- `notes`

## 4. Audit checks
- Missing image-mask pairs.
- Duplicate filenames and duplicate content.
- Corrupt/unreadable files.
- Unexpected dimensions or data types.
- Empty masks and implausible foreground sizes.
- Misaligned image-mask pairs.
- Case/patient leakage across partitions.
- Unexpected mask labels.
- Domain-label inconsistencies.
- Provenance and license/source documentation.

## 5. Storage recommendation
Use separate directories such as:
- `data/raw/`
- `data/audited/`
- `data/processed/fundus/`
- `data/processed/prostate/`
- `manifests/`

Do not create or move these directories until the actual repository layout is inspected and agreed.
