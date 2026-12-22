# Research Decisions Register

Last updated: 2026-12-01

This register distinguishes user-approved decisions from paper facts and unresolved questions. Approved decisions are not to be reopened without new evidence or a clear reason.

## Decision 1 — Local dataset folders
**Status:** APPROVED — provisional  
**Date:** 2026-12-01

**Decision:** Treat the supplied local dataset folders as provisional canonical working datasets for the project, pending provenance verification.

**Implications:**
- They may be inventoried and used as local working sources.
- Their folder names, counts, splits, and preprocessing are observations only.
- Do not claim that the original release provenance or paper split correspondence has been verified.
- Record hashes/manifests and investigate provenance during Phase 1.

## Decision 2 — Fundus and prostate input preparation
**Status:** APPROVED (Updated 2026-12-01 — Phase 1 resolution)  
**Date:** 2026-12-01

**Decision:**
- Fundus (user-confirmed deviation from original Decision 2): use the supplied `ROIs/` (`800×800` DoFE crops) and resize to `256×256`, rather than training a separate simple U-Net cropper from scratch. Record this explicitly as an approved deviation from the primary paper's U-Net cropping step.
- Prostate MRI: use the supplied preprocessed NIfTI data after verifying dimensions, voxel-grid `(i, j, k)` alignment via visual overlays (including `RUNMC`), whole-prostate binarization (`mask > 0`), and prostate-containing slice selection (`1,867` positive axial slices across `116` cases).
- Normalization: use per-volume z-score normalization `(vol - mean) / (std + 1e-8)` for Prostate MRI and per-image channel z-score normalization for Fundus.
- Run separate models and experiments for fundus and prostate, each with its own LODO protocol.
- Do not mix datasets or force identical input dimensions.

**Phase 1 audit evidence:** local `ROIs/` crops match original masks 1:1 in pixel counts and foreground bounding-box sizes across sampled pairs, and no U-Net cropping script or weights exist locally. All `116` prostate volumes are already resampled in-plane to `384×384` in `LPS` orientation with raw unnormalized `float32` intensities.

## Decision 3 — Prostate target-domain validation split
**Status:** APPROVED (Updated 2026-12-01 — Phase 1 resolution)  
**Date:** 2026-12-01

**Paper fact:** The primary paper states that the target domain is divided at patient-case level into 20% validation and 80% test. It states that prostate-containing slices from source domains are used for training.

**Approved implementation protocol:**
1. Train using labelled source-domain data only (all prostate-containing slices from the 5 source domains).
2. Split target cases at patient/case level, never by slice, using fixed `seed = 42` and `round(0.2 * N)` validation cases (`BIDMC: 2/10`, `BMC: 6/24`, `HK: 2/10`, `I2CVB: 4/15`, `RUNMC: 6/24`, `UCL: 3/10`).
3. Use the 20% target validation cases exclusively for validation metrics and checkpoint selection.
4. Do not use target validation cases for gradient updates or Domain Knowledge Bank updates.
5. Keep the 80% target test cases untouched until final evaluation.
6. Record exact patient/case IDs in `manifests/splits/prostate_lodo_splits.json`.

**Disclosure:** the paper does not explicitly state how the validation subset is used. This dissertation uses target-domain validation for checkpoint selection. Describe the protocol honestly as source-domain training with target-domain validation-based checkpoint selection, not as fully target-blind model selection.

## Decision 4 — Fundus OD/OC label and output representation
**Status:** APPROVED (Updated 2026-12-01 — Phase 1 resolution)  
**Date:** 2026-12-01

**Decision:** Use one joint fundus model with a two-channel multi-label output:
- Channel 0: optic cup (OC) probability map; ground truth `OC = (mask == 0)`.
- Channel 1: optic disc (OD) probability map; ground truth `OD = (mask == 0) | (mask == 128)`.
- Pixel value `255` is background.
- Apply independent sigmoid probabilities.
- Use binary cross-entropy supervision for each channel, consistent with independent overlapping structures rather than mutually exclusive softmax classes.
- Preserve and validate the anatomical nesting relationship: cup should lie within disc. Keep the two F3 (`REFUGE training`) `train` nesting violation masks (`g0018`, `n0271`, where `0` touches `255`) as-is without alteration and log them transparently.
- Fundus LODO partitioning: follow the local DoFE `train`/`test` partitions — for each LODO fold, use Source `train` for training, Source `test` for source-only validation, and Held-out Target `test` for final test evaluation (zero target leakage).

**Evidence and attribution:**
- The primary paper describes OD and OC segmentation and reports their results separately, but does not clearly spell out the exact label encoding or whether they are separate model runs or a joint multi-output model.
- The cited DoFE reference implementation uses two output channels, with cup and disc handled as separate sigmoid probability maps. Its training code logs target/prediction channel 0 as cup and channel 1 as disc.
- Therefore this is an approved implementation decision informed by the cited reference implementation; do not claim the primary paper explicitly specifies this exact encoding.

**Important architecture issue to resolve in implementation design:** the primary paper's Intrinsic Attention description uses a single-channel foreground probability map `m`. The implementation must explicitly document and validate how IA is applied to the two output channels (for example, a per-channel application if consistent with the method). Do not silently collapse cup and disc into one map or change the approved output contract.

## Decision 5 — Paper-unspecified implementation details
**Status:** APPROVED  
**Date:** 2026-12-01

**Decision:**
1. First inspect the primary paper, cited references, supplementary material, and official implementation.
2. If a detail cannot be recovered, choose a scientifically appropriate implementation.
3. Record it explicitly as an implementation choice, with rationale.
4. Keep it consistent across comparable experiments.
5. Never present it as a paper-specified fact.

## Decision 6 — Prostate whole-prostate binarization & environment dependencies
**Status:** APPROVED (Phase 1 resolution)  
**Date:** 2026-12-01

**Decision:**
- Binarize prostate MRI masks using `mask > 0` (`{1, 2} -> 1`) across all 6 domains (`BIDMC`, `BMC`, `HK`, `I2CVB`, `RUNMC`, `UCL`) so that multi-zone labels (`[0, 1, 2]` in `BMC` and 29 `RUNMC` cases; `[0, 2]` in `RUNMC Case18`) map consistently to binary whole-prostate masks.
- Install `nibabel` and `opencv-python` in the active Python environment (`C:\Users\rauna\anaconda3\python.exe`).

## Decision 7 — Phase 3 Baseline Architecture, Augmentations & Metrics (Implementation Choices per Decision 5)
**Status:** APPROVED (Phase 3 implementation specification)  
**Date:** 2026-12-01

All items below are explicitly recorded as **Implementation choices** (not paper-specified facts) where the primary paper did not specify exact architectural/metric details:

1. **DeepLabv3+ Backbone & Decoder (`src/models/deeplabv3plus.py`):**
   - Encoder: `torchvision.models.resnet50` with `ResNet50_Weights.IMAGENET1K_V1` and `replace_stride_with_dilation=[False, False, True]` (output stride 16).
   - ASPP: output stride 16 with dilation rates `[6, 12, 18]`, `256` output channels per branch, global image pooling branch, `1280 → 256` projection, `dropout=0.1`.
   - Decoder: `low_level_feat` (`c1`, 256 ch at `H/4×W/4`) projected `256 → 48`, concatenated with bilinearly upsampled ASPP output (`256` ch), followed by two `3×3` conv-BN-ReLU blocks (`304 → 256 → 256`) and a `1×1` classifier (`256 → out_channels`) bilinearly upsampled to `(H, W)`.
   - Feature exposure (`return_features=True`): exposes `low_level_feat` (`c1`), `encoder_blocks` (`[c1, c2, c3, c4]`), `last_enc_feat` (`c4`), `aspp_feat`, and `dec_feat` for Phases 4–6.
   - Task heads: Fundus (`in_channels=3`, `out_channels=2` for Ch0 OC / Ch1 OD, `BCEWithLogitsLoss`); Prostate (`in_channels=3` via 3-channel replication of 1-ch z-scored MRI slice, `out_channels=1`, `BCEWithLogitsLoss`).
2. **Training Augmentations (`src/datasets/`):**
   - Minimal deterministic-seed-compatible flips only during training (`random horizontal flip p=0.5`, `random vertical flip p=0.5`); no augmentations on `val` or `test`.
   - Fundus applies per-image channel z-score normalization `(img - mean) / (std + 1e-8)` on `(3, 256, 256)` float32 tensors.
3. **Evaluation Metrics (`src/metrics/segmentation_metrics.py`):**
   - Binary prediction threshold `0.5` on sigmoid probabilities.
   - **Dice:** `(2 * |P ∩ G| + 1e-6) / (|P| + |G| + 1e-6)` (`1.0` when both `P` and `G` are empty).
   - **2D ASD (in pixels):** symmetric 4-connected contour surface distance `(mean(d(S_P, S_G)) + mean(d(S_G, S_P))) / 2.0` via `scipy.ndimage.distance_transform_edt`; `0.0` if both masks are empty; finite image-diagonal penalty `hypot(H, W)` if exactly one mask is empty (with empty-prediction counts logged explicitly).
   - **Prostate aggregation:** both slice-level macro average (across all positive slices) and case-level average (3D case Dice over stacked positive slices per `case_id`, plus mean 2D slice ASD per `case_id`, macro-averaged across cases).
4. **AMP & Training Harness (`src/train_baseline.py`):**
   - Uses `torch.amp.autocast('cuda')` + `torch.amp.GradScaler('cuda')`, `Adam(lr=1e-3)`, batch sizes `8` (Fundus) / `4` (Prostate), `drop_last=True` on training loader (to prevent `B=1` BatchNorm failure in ASPP pooling), fixed `seed=42`, and `val`-Dice checkpointing.

## Decision 8 — Phase 4 Domain Knowledge Bank (DKB) Implementation Choices (per Decision 5)
**Status:** APPROVED (Phase 4 implementation specification)  
**Date:** 2026-12-01

1. **Concatenated Feature Dimension (`N = 2304`):**
   - **Paper-specified fact:** DKB concatenates features from the first and last encoder layers after bilinear upsampling of the last-layer feature, followed by spatial averaging and dataset/running averaging with momentum `λ = 0.9` and pairwise cosine-similarity divergence `L_div`.
   - **Implementation choice:** Using the Phase 3 `DeepLabV3Plus` ResNet-50 encoder, `c1` (`low_level_feat`, `256` channels, `H/4×W/4`) and bilinearly upsampled `c4` (`last_enc_feat`, `2048` channels, `H/16×W/16 → H/4×W/4`) are concatenated to yield `N = 256 + 2048 = 2304` channels, stored in a registered `float32` buffer `bank` of shape `(K, 2304)` (`K=3` for Fundus, `K=5` for Prostate) alongside a boolean `is_initialized` buffer.
2. **Differentiable Running-Average Bank View:**
   - **Implementation choice:** During training (`self.training` and `update=True`), for each domain `d` present in the current batch, a differentiable view `b_d_new = λ * self.bank[d].detach().clone() + (1 - λ) * b_d_batch` is formed before copying `b_d_new.detach()` into `self.bank[d]`. This allows `L_div` gradients to flow cleanly through `b_d_batch` into the encoder while updating the persistent bank buffer without in-place autograd errors. During `eval()` or `update=False`, `self.bank` is strictly frozen.

## Decision 9 — Phase 5 Extrinsic Attention (EA) Channel Alignment & Placement (Implementation Choice per Decision 5)
**Status:** APPROVED (Phase 5 implementation specification)  
**Date:** 2026-12-01

1. **Multi-Block Pooling & Truncated Gradient Backpropagation:**
   - **Paper-specified fact:** Global average pooling is applied to multiple encoder blocks, concatenated, and passed through a fully connected layer + softmax (with gradient truncated before the FC layer) to predict source-domain weights `V` supervised by MSE against one-hot domain labels (`L_cla`), then used to form bank-weighted `A = V · bank` and residual modulation `F_hat = F * A + F`.
   - **Implementation choice:** Using the 4 ResNet-50 encoder blocks `[c1, c2, c3, c4]` (`[256, 512, 1024, 2048]` channels), concatenated GAP features have dimension `3840`, detached via `pooled.detach()` prior to `nn.Linear(3840, K)`.
2. **Channel Alignment Projection (`2304 -> 2048`):**
   - **Implementation choice:** Because the DKB representation `A = V @ bank` has `N = 2304` channels (`256 + 2048`) whereas the modulated last encoder feature `F` (`c4`) has `2048` channels, `A` is projected via a learnable linear layer `nn.Linear(2304, 2048)` and reshaped to `(B, 2048, 1, 1)` before applying `F_hat = F * A_proj + F`.

## Decision 10 — Phase 6 Intrinsic Attention (IA) & Fundus Two-Channel Integration (Implementation Choices per Decision 5)
**Status:** APPROVED (Phase 6 implementation specification)  
**Date:** 2026-12-01

1. **Pure-PyTorch GPU Boundary Map (`m_bd`) & Spatial-Sum Normalization:**
   - **Paper-specified fact:** IA constructs foreground (`m_f = clamp(m - 0.5, 0)`), background (`m_b = clamp(0.5 - m, 0)`), and Gaussian-smoothed morphological boundary (`m_bd`) region maps from coarse foreground probability `m`, forms three region embeddings `E`, applies scaled pixel-to-region attention, and refines features for final segmentation.
   - **Implementation choice:** Morphological boundary is computed directly on GPU via `F.max_pool2d(b, 3, stride=1, padding=1) - (-F.max_pool2d(-b, 3, stride=1, padding=1))` on `b = (m >= 0.5)` and smoothed with a fixed sum-normalized `5×5` (`sigma=1.0`) 2D Gaussian kernel (`max <= 1`). Each region map is normalized by its spatial sum (`M / (M.sum(dim=-1, keepdim=True) + 1e-6)`) in `float32` prior to `E = M_norm @ f^T` for AMP/FP16 numerical stability.
2. **Two-Channel Fundus IA Integration (Resolving Decision 4 Open Question):**
   - **Implementation choice:** For Prostate (`out_channels=1`), one `IntrinsicAttention` module operates on `(dec_feat, coarse_logits_lowres)`. For Fundus (`out_channels=2`, Ch0 = OC, Ch1 = OD), two dedicated single-channel `IntrinsicAttention` modules (`ia_oc`, `ia_od`) independently refine `(dec_feat, coarse_logits_lowres[:, 0:1])` and `(dec_feat, coarse_logits_lowres[:, 1:2])` and concatenate their outputs into `(B, 2, 256, 256)`. This preserves both Decision 4's independent sigmoid/BCE OC/OD output contract and the paper's single-channel IA formulation.

## Remaining open questions
All core architectural decisions for Phases 3–6 are now resolved and documented. Remaining work is Phase 7 (full LODO training) and Phase 8 (ablations and statistical evaluation).
- Verify external challenge release provenance documentation if needed for dissertation text.
