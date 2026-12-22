# Reproduction Report: Domain-Aware Dual Attention for Generalized Medical Image Segmentation on Unseen Domains

**Primary Reference:** Huilin Lai, Xinyu Zhao, Zhen Li, et al., *"Domain-Aware Dual Attention for Generalized Medical Image Segmentation on Unseen Domains,"* IEEE Journal of Biomedical and Health Informatics (IEEE JBHI), Vol. 27, No. 5, pp. 2399–2410, May 2023.  
**Tasks Covered:** Retinal Fundus Optic Cup (OC) & Optic Disc (OD) Segmentation (4-Domain LODO) and Prostate T2-Weighted MRI Segmentation (6-Domain LODO).  
**Environment:** Python `3.12.4`, PyTorch `2.6.0+cu124`, `nibabel 5.3.3`, `opencv-python 4.11.0`, `numpy 1.26.4`, `scipy 1.11.4`, `pandas 2.2.2`, `matplotlib 3.8.4`, `scikit-learn 1.4.2`, NVIDIA GeForce RTX 3050 6GB Laptop GPU.

---

## 1. Epistemic Provenance & Protocol Overview

Throughout this reproduction, every architectural detail, protocol rule, and measurement is categorized explicitly according to project governance rules:

- **Paper-specified fact:** Architecture formulations (Eqs. 1–12), loss components, optimization schedule (`20` pretraining + `80` full training epochs, Adam optimizer, `lr_high = 1e-3` switching to `lr_low = 2e-4`, DKB momentum `0.9`), and benchmark figures in Tables II–III of Lai et al. (2023).
- **User-confirmed decision:** Formal approvals documented in [research_decisions.md](file:///c:/Users/rauna/Dissertation2/docs/research_decisions.md) (Decisions 1–10) and Phase 9 instructions, including dataset provenance, Fundus two-channel output design, Prostate target-validation checkpointing, zero-training IA evaluation, and Phase 8 deferral.
- **Implementation choice:** Engineering decisions required where paper specifications left architectural or metric details open (e.g., `torchvision` ResNet-50 OS=16 DeepLabv3+ decoder widths, `nn.Linear(2304, 2048)` EA projection, independent `ia_oc`/`ia_od` modules for 2-channel Fundus output, batch sizes fitted to 6 GB VRAM, flip-only augmentations, and 2D pixel ASD).
- **Observed local-data fact:** Exact file counts, split manifests, training logs, evaluation JSONs, and generated figures verified directly against local artifacts.

---

## 2. Method Architecture & Implementation Mapping

### 2.1 Backbone & Dual-Attention Modules
- **Backbone ([deeplabv3plus.py](file:///c:/Users/rauna/Dissertation2/src/models/deeplabv3plus.py), Decision 7):** Modular DeepLabv3+ built on `torchvision.models.resnet50` (`IMAGENET1K_V1`, `output_stride=16` with `replace_stride_with_dilation=[False, False, True]`), ASPP with dilation rates `[6, 12, 18]` (`256` ch), `low_level_proj` (`256 -> 48`), and a `256`-channel decoder fusion block (`304 -> 256 -> 256`). *(Paper-specified backbone class + Implementation choice on exact torchvision/ASPP configuration.)*
- **Domain Knowledge Bank ([dkb.py](file:///c:/Users/rauna/Dissertation2/src/models/dkb.py), Decision 8):** Registered `float32` buffer `bank` of shape `(K, 2304)` (`K=3` for Fundus, `K=5` for Prostate; `N = 256 + 2048 = 2304` concatenating `c1` and bilinearly upsampled `c4` followed by spatial global average pooling `cat_feat.mean(dim=(2, 3))` per Eq. 1). Initialized via source-dataset averaging after epoch 20 (`initialize_from_loader`), updated during source training via differentiable running-average views with `momentum = 0.9` (`Eq. 2–3`), supervised by pairwise cosine-similarity divergence `L_div`, and kept strictly frozen (`update_dkb=False`) during validation and test inference. *(Paper-specified equations + Implementation choice on differentiable running-average bank view.)*
- **Extrinsic Attention ([extrinsic_attention.py](file:///c:/Users/rauna/Dissertation2/src/models/extrinsic_attention.py), Decision 9):** Global-average-pools all four ResNet-50 encoder stages `[c1, c2, c3, c4]` (`256 + 512 + 1024 + 2048 = 3840` ch), applies **truncated gradient backpropagation** (`pooled.detach()`) before `nn.Linear(3840, K)` + `Softmax(dim=1)` to obtain domain similarity weights `V` (`Eq. 4`), computes MSE domain classification loss `L_cla = ((v_hat - v) ** 2).mean()` against one-hot domain labels (`Eq. 5`), forms `A = V @ bank` (`2304` ch), aligns dimensions via `nn.Linear(2304, 2048)` (`Implementation choice`), and modulates bottleneck features via residual channel weighting `F_hat = F * A_proj + F` (`Eq. 6`). *(Paper-specified formulation + Implementation choice on `2304 -> 2048` projection.)*
- **Intrinsic Attention ([intrinsic_attention.py](file:///c:/Users/rauna/Dissertation2/src/models/intrinsic_attention.py), Decision 10):** Refines `256`-channel decoder features `dec_feat` using three region maps built from `m = sigmoid(coarse_logits_lowres)`: foreground `m_f = clamp(m - 0.5, 0)`, background `m_b = clamp(0.5 - m, 0)`, and a pure-PyTorch `5×5` (`sigma=1.0`) Gaussian-smoothed morphological boundary map `m_bd = dilation(b) - erosion(b)` on `b = (m >= 0.5)` (`Eq. 7`). Spatial-sum normalization in `float32` forms region embeddings `E` (`(B, 3, 256)`, `Eq. 8`), followed by scaled pixel-to-region attention (`phi`, `psi`, `delta`, `rho`, `Eqs. 9–10`) and a residual refinement head `final_logits_lowres = coarse_logits_lowres + refine_head(refine_conv([f, t]))`. *(Paper-specified equations + Implementation choice on GPU morphological smoothing and `float32` sum normalization.)*
- **Fundus 2-Channel IA Integration ([dual_attention_net.py](file:///c:/Users/rauna/Dissertation2/src/models/dual_attention_net.py), Decisions 4 & 10):** Because Fundus predicts joint two-channel independent sigmoid probabilities (`Ch0 = OC`, `Ch1 = OD`), two dedicated single-channel modules (`ia_oc`, `ia_od`) independently refine `(dec_feat, coarse_logits_low[:, 0:1])` and `(dec_feat, coarse_logits_low[:, 1:2])` and concatenate outputs into `(B, 2, 256, 256)`. *(Implementation choice preserving Decision 4's independent multi-label contract and the paper's single-channel IA design.)*

### 2.2 Training Objective & Two-Stage Schedule ([train_lodo.py](file:///c:/Users/rauna/Dissertation2/src/train_lodo.py))
- **Stage 1 (Epochs 1–20):** Pretrain backbone + decoder on source `train` split using `mode="pretrain"`, `Adam(lr=1e-3)`, AMP (`torch.amp.autocast("cuda")`), and `BCEWithLogitsLoss(coarse_logits, y)`.
- **Stage 2 (Post-Epoch 20):** Compute initial source domain prototypes via `model.initialize_dkb(dkb_init_loader, device)` (`augment=False`).
- **Stage 3 (Epochs 21–100):** Jointly train full model (`mode="full"`, `update_dkb=True` strictly on source `train` batches) with `Adam` (`lr = 1e-3` for full epochs `1..20`, switching to `lr = 2e-4` for full epochs `21..80`), `dkb_momentum = 0.9`, fixed `seed = 42`, and loss weights (`alpha1 = 0.1`, `alpha2 = 0.1`):
  `L_all = BCEWithLogits(coarse_logits, y) + BCEWithLogits(final_logits, y) + 0.1 * L_cla + 0.1 * L_div`.

---

## 3. Protocol Decisions, Local Data Facts & Transparent Disclosures

Key approved decisions and documented deviations relative to Lai et al. (2023) (see [research_decisions.md](file:///c:/Users/rauna/Dissertation2/docs/research_decisions.md)):

1. **Fundus Representation & Nesting Integrity (Decisions 1 & 4, Observed local-data fact):** Joint two-channel multi-label masks derived from raw grayscale PNG values (`OC = (mask == 0)`, `OD = (mask == 0) | (mask == 128)`, `255 = background`). Two anatomical nesting violations observed locally in `F3` `train` (`g0018`, `n0271`) were preserved unaltered and logged transparently; Phase 7 test evaluations logged `0` prediction nesting violations across all 4 folds.
2. **Fundus Preprocessing & Partitioning Deviation (Decision 2 update & Decision 4, User-confirmed decision):** Rather than training a separate simple U-Net optic-disc cropper from scratch, the supplied DoFE `800×800` `ROIs/` crops were resized to `256×256` with per-image channel z-score normalization. LODO splits follow local DoFE `train`/`test` partitions (`F1`: 50/51, `F2`: 99/60, `F3`: 320/80, `F4`: 320/80): for each fold, Source `train` trains the model, Source `test` forms the source-only validation pool (`best_model.pt` selection by highest validation `mean_dice`), and Held-out Target `test` remains untouched until final one-time evaluation.
3. **Prostate MRI Preprocessing & Target-Validation Disclosure (Decisions 2, 3 & 6, User-confirmed decision):** Across all 6 Prostate domains (`BIDMC`: 12 cases, `BMC`: 30, `HK`: 12, `I2CVB`: 19, `RUNMC`: 30, `UCL`: 13; `116` cases and `1,867` prostate-containing slices total), multi-zone masks (`{1, 2}`) were binarized to whole-prostate masks (`mask > 0`) on `384×384` voxel-grid axial slices (visually verified via `RUNMC` and multi-domain overlays in Phase 2) with per-volume z-score normalization. Each LODO fold trains on all positive slices from the 5 source domains, uses **`20%` target-domain validation cases** (`2`–`6` cases per domain at fixed `seed=42`) strictly for validation metrics and `best_model.pt` checkpoint selection (highest `val case_dice`, with zero gradients and zero DKB updates), and evaluates **once** on the untouched **`80%` target test cases** (`10`–`24` cases per domain). As required by Decision 3, this is explicitly disclosed as source-domain training with target-domain validation-based checkpoint selection rather than target-blind model selection.
4. **ASD Metric Units & Empty-Slice Handling (Decision 7, Implementation choice):** Both tasks compute symmetric 2D slice ASD in **pixels (`px`)** at network resolution (`256×256` Fundus, `384×384` Prostate) rather than physical `[mm]` spacing (physical spacing was absent for cropped Fundus ROIs and omitted across resized `384×384` Prostate slices). Non-empty ground truth with empty foreground predictions receives the finite diagonal penalty (`362.04 px` for `256×256`, `543.06 px` for `384×384`).
5. **Augmentations & GPU Batch Sizing (Decision 7, Implementation choices):** Training uses minimal deterministic-seed horizontal/vertical flips (`p=0.5`) without intensity/gamma jitter; batch sizes were set to `8` (Fundus) and `4` (Prostate) with `drop_last=True` to fit the 6 GB RTX 3050 GPU.
6. **Phase 8 Deferral (User-confirmed decision):** Due to local GPU compute and time constraints (`30.17` cumulative GPU hours across the 10 full Phase 7 LODO folds), multi-fold retraining ablations were skipped per user instruction and replaced by a zero-training `coarse_logits` vs. `final_logits` evaluation ([check_ia_coarse_vs_final.py](file:///c:/Users/rauna/Dissertation2/scripts/eval/check_ia_coarse_vs_final.py)) across all 10 saved checkpoints.

---

## 4. Quantitative LODO Results vs. Primary Paper (Phase 7)

All 10 folds completed the full 100-epoch schedule (`20` pretrain + `80` full) with `seed=42`, and target test sets were evaluated strictly once using `best_model.pt`. Standard deviations follow population convention (`ddof=0`) matching [aggregate_lodo.py](file:///c:/Users/rauna/Dissertation2/src/aggregate_lodo.py).

### 4.1 Retinal Fundus 4-Fold LODO ([summary.json](file:///c:/Users/rauna/Dissertation2/runs/phase7_lodo/fundus/summary.json))

| Fold (Target Domain) | Best Ep (Val Mean Dice) | OC Dice (%) | Paper OC (%) | OD Dice (%) | Paper OD (%) | Mean Dice (%) | OC ASD (px) | OD ASD (px) | Mean ASD (px) | Paper OC / OD ASD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **F1** (`Drishti-GS`, `n=51`) | 51 (`91.85%`) | `85.25` | `85.68` | `94.78` | `96.33` | `90.02` | `4.93` | `2.97` | `3.95` | `14.81 / 6.56` |
| **F2** (`RIM-ONE-r3`, `n=60`) | 97 (`92.67%`) | `78.36` | `80.07` | `89.63` | `92.15` | `84.00` | `10.45` | `4.86` | `7.65` | `13.00 / 11.16` |
| **F3** (`REFUGE train`, `n=80`) | 47 (`92.53%`) | `84.20` | `87.06` | `93.75` | `92.58` | `88.97` | `3.53` | `2.85` | `3.19` | `9.27 / 10.49` |
| **F4** (`REFUGE val`, `n=80`) | 97 (`91.81%`) | `79.63` | `87.85` | `92.06` | `94.01` | `85.85` | `3.72` | `2.84` | `3.28` | `6.69 / 6.69` |
| **Aggregate Mean ± SD** | — | **`81.86 ± 2.92`** | `85.17 ± 3.04` | **`92.56 ± 1.95`** | `93.77 ± 1.63` | **`87.21 ± 2.41`** | **`5.66 ± 2.82`** | **`3.38 ± 0.85`** | **`4.52 ± 1.83`** | `10.94±3.17 / 8.73±2.11` |

*Observed Fundus Runtime & Integrity:* Total Fundus GPU runtime across 4 folds was `16,504.30 s` (`4.58 h`), peak VRAM `2,123.03 MB`. Across all `271` unseen target test images, only `1` empty OC prediction occurred (`F2`), and `0` cup-outside-disc anatomical nesting violations occurred. Reproduction closely tracks paper trends on `F1`, `F2`, and `F3` (slightly exceeding Table II OD Dice on `F3`: `93.75%` vs. `92.58%`), with a wider OC gap on `F4` (`79.63%` vs. `87.85%`) where `REFUGE val` exhibits strong illumination/contrast differences relative to `F1`–`F3`. Fundus ASD magnitudes cannot be compared 1:1 numerically because ours are measured in `256×256` pixels while Lai et al. Table II lists physical/original-scale units.

### 4.2 Prostate MRI 6-Fold LODO ([summary.json](file:///c:/Users/rauna/Dissertation2/runs/phase7_lodo/prostate/summary.json))

| Fold (Paper Dom) | Test Cases / Slices | Best Ep (Val Case Dice) | Case Dice (%) | Paper Dice (%) | Slice Dice (%) | Case ASD (px) | Slice ASD (px) | Paper ASD `[mm]` | Empty Preds | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BIDMC** (Dom 5) | 10 / 216 | 23 (`84.53%`) | `82.42` | `90.78` | `71.22` | `31.38` | `28.89` | `0.49` | `8` | `16,575.95` |
| **BMC** (Dom 2) | 24 / 305 | 35 (`89.24%`) | `89.66` | `89.45` | `86.28` | `4.33` | `4.48` | `0.66` | `0` | `14,682.08` |
| **HK** (Dom 6) | 10 / 133 | 29 (`86.50%`) | `85.81` | `90.86` | `79.01` | `7.30` | `9.05` | `0.39` | `1` | `16,288.58` |
| **I2CVB** (Dom 3) | 15 / 369 | 40 (`88.16%`) | `81.44` | `85.88` | `80.11` | `5.87` | `5.68` | `1.04` | `0` | `13,501.11` |
| **RUNMC** (Dom 1) | 24 / 347 | 57 (`88.27%`) | `91.06` | `91.07` | `87.94` | `5.66` | `5.51` | `0.46` | `1` | `14,287.59` |
| **UCL** (Dom 4) | 10 / 135 | 83 (`90.94%`) | `88.70` | `90.82` | `84.10` | `7.46` | `8.07` | `0.49` | `1` | `16,768.15` |
| **Aggregate Mean ± SD** | **93 / 1,505** | — | **`86.51 ± 3.61`** | `89.81 ± 1.84` | **`81.44 ± 5.55`** | **`10.33 ± 9.47`** | **`10.28 ± 8.47`** | `0.59 ± 0.22` | **11 / 1,505** | **`92,103.46`** |

*Observed Prostate Runtime & Variance Analysis:* Peak VRAM was `2,242.89 MB`; cumulative runtime across 6 folds was `25.58 h`. On `RUNMC` (`91.06%` vs. `91.07%`) and `BMC` (`89.66%` vs. `89.45%`), our reproduction matches Table III within `0.2` percentage points, and `UCL` (`88.70%` vs. `90.82%`) is within `2.1` points. Lower Dice on `BIDMC` (`82.42%`) and `I2CVB` (`81.44%`) and the `31.38 px` Case ASD spike on `BIDMC` reflect: (1) early checkpoint selection on small 2-case validation subsets (`BIDMC` ep `23`, `HK` ep `29`), (2) `8` empty apex/base slice predictions in `BIDMC` each incurring the `543.06 px` diagonal ASD penalty, (3) minimal flip-only augmentations without intensity/bias-field perturbations for strong domain shifts, and (4) `2D` slice-wise pixel ASD vs. physical `[mm]` ASD.

---

## 5. Zero-Training Intrinsic Attention Refinement Check ([ia_coarse_vs_final.json](file:///c:/Users/rauna/Dissertation2/runs/phase7_lodo/ia_coarse_vs_final.json))

Evaluating `coarse_logits` (pre-IA decoder output) against `final_logits` (post-IA output) on identical saved `best_model.pt` checkpoints (with `final_logits` verified within `< 1e-5` of saved `test_results.json` across all 10 folds) isolates IA's structural refinement without retraining:

| Task / Scope | Coarse Dice | Final Dice | Dice Delta (`Final − Coarse`) | Coarse ASD (px) | Final ASD (px) | ASD Delta (`Final − Coarse`) |
|---|---:|---:|---:|---:|---:|---:|
| **Fundus `F1` (`Drishti-GS`)** | `84.81%` OC / `94.56%` OD | `85.25%` OC / `94.79%` OD | `+0.44%` OC / `+0.22%` OD | `4.08` mean | `3.95` mean | `-0.130` |
| **Fundus `F2` (`RIM-ONE-r3`)** | `78.45%` OC / `89.77%` OD | `78.36%` OC / `89.63%` OD | `-0.09%` OC / `-0.14%` OD | `7.59` mean | `7.65` mean | `+0.069` |
| **Fundus `F3` (`REFUGE train`)** | `83.73%` OC / `93.75%` OD | `84.20%` OC / `93.75%` OD | `+0.48%` OC / `-0.01%` OD | `3.24` mean | `3.19` mean | `-0.045` |
| **Fundus `F4` (`REFUGE val`)** | `79.52%` OC / `91.77%` OD | `79.63%` OC / `92.06%` OD | `+0.11%` OC / `+0.29%` OD | `3.32` mean | `3.28` mean | `-0.032` |
| **Fundus 4-Fold Aggregate** | **`81.63%` OC / `92.46%` OD** (`87.05%` mean) | **`81.86%` OC / `92.56%` OD** (`87.21%` mean) | **`+0.23%` OC / `+0.09%` OD** (`+0.16%` mean) | **`4.55` mean** | **`4.52` mean** | **`-0.035`** |
| **Prostate `BIDMC`** | `82.39%` case / `71.15%` slice | `82.42%` case / `71.22%` slice | `+0.03%` case / `+0.08%` slice | `31.40` case | `31.38` case | `-0.018` |
| **Prostate `BMC`** | `89.65%` case / `86.24%` slice | `89.66%` case / `86.28%` slice | `+0.02%` case / `+0.04%` slice | `5.63` case | `4.33` case | **`-1.301`** |
| **Prostate `HK`** | `85.65%` case / `78.60%` slice | `85.81%` case / `79.01%` slice | `+0.16%` case / `+0.41%` slice | `7.38` case | `7.30` case | `-0.079` |
| **Prostate `I2CVB`** | `81.45%` case / `80.11%` slice | `81.44%` case / `80.11%` slice | `-0.01%` case / `-0.00%` slice | `5.87` case | `5.87` case | `-0.001` |
| **Prostate `RUNMC`** | `91.02%` case / `87.89%` slice | `91.06%` case / `87.94%` slice | `+0.04%` case / `+0.05%` slice | `5.68` case | `5.66` case | `-0.018` |
| **Prostate `UCL`** | `88.86%` case / `84.32%` slice | `88.70%` case / `84.10%` slice | `-0.16%` case / `-0.22%` slice | `7.40` case | `7.46` case | `+0.052` |
| **Prostate 6-Fold Aggregate** | **`86.50%` case / `81.39%` slice** | **`86.51%` case / `81.44%` slice** | **`+0.01%` case / `+0.06%` slice** | **`10.56` case** | **`10.33` case** | **`-0.228`** |

**Interpretation of Modest Average Deltas & High-Impact Boundary Cases:** Because the full network jointly trains for 80 epochs with direct BCE supervision on *both* heads (`BCE(coarse, y) + BCE(final, y)`), the shared `dec_feat` representation is already strongly optimized for `coarse_logits` at convergence. IA therefore operates as a targeted residual boundary sharpener, delivering positive average gains on `3/4` Fundus folds and lowering Case ASD on `5/6` Prostate folds (`-0.228 px` aggregate). On hard boundary slices, IA produces substantial corrections: `HK Case42 z=3` rises from `26.39%` to `44.88%` (`+18.50%` Dice), and `BMC Case29 z=26` recovers from an empty coarse prediction (`0.00% -> 4.22%`), eliminating a `543.06 px` diagonal penalty and reducing `BMC` Case ASD by `-1.301 px`.

---

## 6. Qualitative, Feature-Space & Failure-Mode Analysis

All figures were generated at 300 DPI via [generate_figures.py](file:///c:/Users/rauna/Dissertation2/scripts/eval/generate_figures.py) strictly from saved checkpoints and visually verified via image inspection.

1. **Median Unseen-Domain Overlays ([qualitative_overlays.png](file:///c:/Users/rauna/Dissertation2/figures/qualitative_overlays.png)):** Across all 4 Fundus test folds (`F1_gdrishtiGS_074`, `F2_N-32-R`, `F3_g0033`, `F4_V0350`) and all 6 Prostate test folds (`BIDMC Case11 z=14`, `BMC Case21 z=15`, `HK Case47 z=7`, `I2CVB Case06 z=37`, `RUNMC Case16 z=4`, `UCL Case37 z=11`), median predictions closely trace anatomical boundaries (`87.4%–96.2%` OD Dice, `78.4%–89.4%` OC Dice, `86.4%–92.8%` Prostate Dice).
2. **Intrinsic Attention Refinement ([ia_refinement.png](file:///c:/Users/rauna/Dissertation2/figures/ia_refinement.png)):** Side-by-side coarse vs. final probability heatmaps and ROI contours confirm boundary tightening on ambiguous peripheral contours (`F1_gdrishtiGS_001`: `82.90% -> 84.82%`; `F4_V0055`: `79.78% -> 81.22%`; `HK Case42 z=3`: `26.39% -> 44.88%`; `RUNMC Case04 z=18`: `76.66% -> 78.21%`).
3. **t-SNE Feature Distributions ([tsne_features.png](file:///c:/Users/rauna/Dissertation2/figures/tsne_features.png)):** Extracting global-average-pooled `c4` and EA-modulated `F_hat` (`2048`-dim) from the `F1` Fundus model (`51` unseen `F1` test + `50` each from `F2/F3/F4` source validation) and the `BIDMC` Prostate model (`40` unseen `BIDMC` test + `40` each from `BMC/HK/I2CVB/RUNMC/UCL` source training) reveals structured domain separation rather than adversarial feature collapse—consistent with EA's design, which modulates channels via soft domain similarity weights `V` over DKB prototypes (`L_cla` + `L_div`). In Fundus (`F1` model), `F1` (`Drishti-GS`) overlays the same manifold branch as `F2` (`RIM-ONE-r3`), aligning with `F1`'s strong generalization (`90.02%` mean Dice). Conversely, in Prostate (`BIDMC` model), unseen `BIDMC` slices remain predominantly separated from `RUNMC/BMC/UCL/I2CVB/HK` clusters in both `c4` and `F_hat`, visually corroborating `BIDMC`'s lower `82.42%` Case Dice relative to `RUNMC` (`91.06%`) and `BMC` (`89.66%`).
4. **Failure Modes ([failure_cases.png](file:///c:/Users/rauna/Dissertation2/figures/failure_cases.png)):** Worst-case unseen predictions highlight three primary failure modes:
   - *Illumination/contrast shift:* `F2_S-8-R` segments OD (`80.3%`) while collapsing OC to an empty mask (`0.0%` OC Dice, `184.9 px` Mean ASD).
   - *Cup boundary ambiguity:* `F1_ndrishtiGS_096` segments OD accurately (`94.0%`) while over-segmenting a small inner cup (`16.5%` OC Dice).
   - *Apex/base small-gland miss & false positives:* `BIDMC Case02 z=17` produces an empty prediction (`0.0%` Dice, `543.06 px` diagonal penalty), while `BIDMC Case00 z=36` hallucinates a false-positive region next to bright pelvic tissue (`0.0%` Dice, `43.01 px` ASD).

---

## 7. Limitations, Reproducibility Gaps & Future Work

1. **Deferred Component Ablations (Phase 8):** Because multi-fold retraining ablations were skipped due to compute limits, isolating DKB+EA gains over vanilla DeepLabv3+ across all 10 LODO folds remains open for future compute budgets (prioritizing high-shift folds `F4`, `BIDMC`, and `I2CVB`).
2. **Prostate Validation Protocol:** Using `20%` held-out target cases strictly for checkpoint selection (zero gradients, zero DKB updates) followed Decision 3 (`BIDMC`/`HK` had only 2 validation cases, picking early epochs `23` and `29`). Source-only or cross-source validation should be explored for strictly target-blind model selection.
3. **Minimal Augmentations & ASD Units:** Adding intensity/contrast/bias-field augmentations (e.g., gamma/brightness perturbations) and recording physical spacing metadata would directly test whether `F4`, `BIDMC`, and `I2CVB` gaps shrink under richer intensity invariance and enable exact `[mm]` comparison against Table III.
4. **Apex/Base MRI Slice Sensitivity:** Incorporating 2.5D adjacent-slice context or connected-component filtering could reduce isolated empty predictions (`11 / 1,505` slices overall, `8` in `BIDMC`).
