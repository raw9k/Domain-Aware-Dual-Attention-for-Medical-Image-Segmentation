# Experiment Log

## Project status
- Phase 0 (Specification & Paper Audit): Complete.
- Phase 1 (Dataset Audit & Provenance Verification): Complete (`manifests/fundus_audit_manifest.csv`, `manifests/prostate_audit_manifest.csv`).
- Phase 2 (Preprocessing, Visual Verification & LODO Splits): Complete (`data/processed/{fundus,prostate}/`, `manifests/splits/{fundus,prostate}_lodo_splits.json`).
- Phase 3 (Baseline Segmentation, Evaluation Metrics & 2-Epoch Sanity Checks): Complete (5/5 unit tests passing; 2-epoch GPU sanity checks verified on Fundus `F1` and Prostate `BIDMC`; target test sets untouched).
- Phase 4 (Domain Knowledge Bank): Complete (`src/models/dkb.py`; 6/6 unit + GPU smoke tests passing in `tests/test_phase4_dkb.py`).
- Phase 5 (Extrinsic Attention): Complete (`src/models/extrinsic_attention.py`; 5/5 unit + GPU integration tests passing in `tests/test_phase5_ea.py`).
- Phase 6 (Intrinsic Attention & Full Dual-Attention Network Assembly): Complete (`src/models/intrinsic_attention.py`, `src/models/dual_attention_net.py`; 4/4 unit + GPU sanity tests passing in `tests/test_phase6_ia.py`).
- Phase 7A (Fundus 4-Fold LODO Reproduction): Complete (`runs/phase7_lodo/fundus/summary.json`; all 4 folds `F1`–`F4` trained 20 pretrain + 80 full epochs and evaluated once on held-out target test sets).
- Phase 7B (Prostate MRI 6-Fold LODO Reproduction): Complete (`runs/phase7_lodo/prostate/summary.json`; all 6 folds `BIDMC`, `BMC`, `HK`, `I2CVB`, `RUNMC`, `UCL` trained 20 pretrain + 80 full epochs and evaluated once on held-out 80% target test cases).
- Phase 8 (Multi-Fold Ablation Retraining): Skipped per user decision due to local GPU compute/time constraints (`~30.2` cumulative GPU hours in Phase 7).
- Phase 9 (Dissertation Visualizations & Final Reporting): Complete (`scripts/eval/check_ia_coarse_vs_final.py`, `scripts/eval/generate_figures.py`, `runs/phase7_lodo/ia_coarse_vs_final.json`, 4 PNGs in `figures/`, and `docs/dissertation_report.md`).

## Approved experimental design
### Fundus
- Four domains: Drishti-GS, RIM-ONE-r3, REFUGE training, REFUGE validation.
- Separate task-specific fundus model.
- Joint two-channel output: channel 0 OC, channel 1 OD.
- Independent sigmoid/BCE supervision.
- LODO: hold out one fundus domain at a time.
- Paper input size: 256×256 after OD-centred 800×800 crop.

### Prostate MRI
- Six domains: BIDMC, BMC, HK, I2CVB, RUNMC, UCL.
- Separate task-specific prostate model.
- LODO: hold out one domain at a time.
- Paper input size: 384×384 axial slices.
- Target cases split 20% validation / 80% test at patient/case level.
- Validation used only for checkpoint selection; test untouched until final evaluation.

## Paper-reported training settings
| Setting | Fundus | Prostate |
|---|---:|---:|
| Input size | 256×256 | 384×384 |
| Batch size | 8 | 4 |
| Backbone pretraining | 20 epochs | 20 epochs |
| Whole-network training | 80 epochs | 80 epochs |
| Optimizer | Adam | Adam |
| Initial learning rate | 1e-3 | 1e-3 |
| Final 60-epoch learning rate | 2e-4 | 2e-4 |
| DKB momentum λ | 0.9 | 0.9 |
| α1, α2 | 0.1, 0.1 | 0.1, 0.1 |

Verify exact scheduling interpretation and other missing training details against the primary paper and official implementation before coding.

## Planned experiment matrix
- Fundus: 4 LODO folds.
- Prostate: 6 LODO folds.
- Total primary LODO evaluations: 10 held-out-domain folds, with separate task pipelines and configurations.

## Run record template
For every run, record:
- Run ID:
- Date/time:
- Task:
- Held-out target domain:
- Source domains:
- Dataset manifest version/hash:
- Split manifest path/hash:
- Random seed:
- Code commit:
- Python/PyTorch/CUDA versions:
- Hardware:
- Model/backbone configuration:
- Input dimensions:
- Batch size:
- Optimizer:
- Learning-rate schedule:
- Loss terms and weights:
- DKB/EA/IA configuration:
- Checkpoint-selection rule:
- Validation metrics:
- Final test metrics:
- Runtime:
- Deviations from paper:
- Notes/issues:

## Metrics to report
- Dice (higher is better).
- ASD (lower is better).

### Explicit Phase 3 Metric Definitions (Implementation Choices per Decision 5)
- **Thresholding:** Sigmoid probability maps binarized at threshold `0.5` (`prob >= 0.5`).
- **Dice (2D / per-case):**
  $$\text{Dice}(P, G) = \frac{2 |P \cap G| + \epsilon}{|P| + |G| + \epsilon}, \quad \epsilon = 10^{-6}$$
  If both $P$ and $G$ are empty ($|P| = |G| = 0$), $\text{Dice} = 1.0$.
- **ASD dimensionality & physical spacing:** **2D symmetric boundary distance in pixels** (no physical-spacing weighting in Phase 3; Fundus images have no pixel-pitch metadata, and Prostate slices are evaluated in the uniform `384×384` axial plane).
- **2D Boundary Extraction:** 4-connected contour pixels $S(M) = M \oplus \text{binary\_erosion}(M, \text{cross}_{3\times 3}, \text{border\_value}=0)$.
- **Symmetric 2D ASD:**
  $$\text{ASD}(P, G) = \frac{1}{2} \left( \frac{1}{|S_P|} \sum_{p \in S_P} \min_{g \in S_G} \|p - g\|_2 + \frac{1}{|S_G|} \sum_{g \in S_G} \min_{p \in S_P} \|g - p\|_2 \right)$$
  computed via `scipy.ndimage.distance_transform_edt`.
- **Empty-mask behavior:** If $|P| = |G| = 0$, $\text{ASD} = 0.0$. If exactly one of $P$ or $G$ is empty, $\text{ASD} = \sqrt{H^2 + W^2}$ (image diagonal penalty: `362.0387` px for `256×256`, `543.0580` px for `384×384`), and empty-prediction counts are logged alongside metrics.
- **Aggregation:**
  - *Fundus:* Per-image OC Dice/ASD and OD Dice/ASD averaged across validation images, plus macro mean `0.5 * (OC + OD)`.
  - *Prostate:* Both **slice-level** macro average across all positive slices and **case-level** macro average across patients (per-case Dice computed over each patient's stacked positive slices `(Z_pos, H, W)` and per-case ASD computed as the mean of 2D slice ASDs for that patient).
- **Post-processing:** None (no morphological hole filling, connected-component filtering, or nesting projection applied to predictions).

Do not compare results with paper tables until full LODO reproduction (Phase 7) and protocol alignment are complete.

## Ablations
Ablations are deferred until the full method has been reproduced:
- Remove DKB.
- Remove EA.
- Remove IA.
- Other ablations only if supported by the paper or explicitly approved.

Do not invent or report results before experiments are run.

## Phase 3 Sanity Check Run Records (2-Epoch Baseline Pipeline Verification Only)
- **Run ID:** `phase3_sanity_fundus_F1`
  - **Date/time:** 2026-12-01
  - **Command:** `python src/train_baseline.py --task fundus --target-domain F1 --epochs 2 --batch-size 8 --lr 1e-3 --seed 42 --amp --output-dir runs/phase3_sanity/fundus_F1`
  - **Held-out target / Sources:** `F1` (test untouched) / `F2, F3, F4` (`train=739`, `val=220`)
  - **Split manifest:** `manifests/splits/fundus_lodo_splits.json`
  - **Environment:** Python `3.12.4`, PyTorch `2.6.0+cu124`, CUDA `True`, GPU `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, AMP `True`
  - **Model:** `DeepLabV3Plus(ResNet-50 ImageNet1K_V1, OS=16, ASPP=[6,12,18], dec=256, out=2)`
  - **Checkpoint rule:** Best `val mean_dice` (Epoch 1: `0.849420`)
  - **Results:** Ep1 `train_loss=0.108010`, `val_loss=0.038071`, `oc_dice=0.784819`, `od_dice=0.914022`, `mean_dice=0.849420`, `oc_asd=7.501866`, `od_asd=3.511024`, `mean_asd=5.506445`, `time=92.301s`, `peak_vram=1267.39 MB`; Ep2 `train_loss=0.030707`, `val_loss=0.030538`, `oc_dice=0.774576`, `od_dice=0.919745`, `mean_dice=0.847160`, `oc_asd=10.766565`, `od_asd=3.248497`, `mean_asd=7.007531`, `time=30.450s`, `peak_vram=1266.52 MB`.
  - **Notes:** Pipeline sanity check only (no DKB/EA/IA; target test untouched).
- **Run ID:** `phase3_sanity_prostate_BIDMC`
  - **Date/time:** 2026-12-01
  - **Command:** `python src/train_baseline.py --task prostate --target-domain BIDMC --epochs 2 --batch-size 4 --lr 1e-3 --seed 42 --amp --output-dir runs/phase3_sanity/prostate_BIDMC`
  - **Held-out target / Sources:** `BIDMC` (`val=2 cases / 45 slices`; `test=10 cases` untouched) / `BMC, HK, I2CVB, RUNMC, UCL` (`train=1606 slices`)
  - **Split manifest:** `manifests/splits/prostate_lodo_splits.json`
  - **Environment:** Python `3.12.4`, PyTorch `2.6.0+cu124`, CUDA `True`, GPU `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, AMP `True`
  - **Model:** `DeepLabV3Plus(ResNet-50 ImageNet1K_V1, OS=16, ASPP=[6,12,18], dec=256, out=1)`
  - **Checkpoint rule:** Best `val case_dice` (Epoch 2: `0.756282`)
  - **Results:** Ep1 `train_loss=0.054301`, `val_loss=0.082757`, `slice_dice=0.586926`, `slice_asd=63.075219`, `case_dice=0.640112`, `case_asd=62.328726`, `empty_preds=4`, `time=191.246s`, `peak_vram=1370.24 MB`; Ep2 `train_loss=0.022911`, `val_loss=0.055398`, `slice_dice=0.671627`, `slice_asd=48.717348`, `case_dice=0.756282`, `case_asd=57.644028`, `empty_preds=3`, `time=106.577s`, `peak_vram=1370.24 MB`.
  - **Notes:** Pipeline sanity check only (no DKB/EA/IA; target test untouched).

## Phase 4 DKB Verification Record
- **Date:** 2026-12-01
- **Command:** `python tests/test_phase4_dkb.py`
- **Results:** 6/6 tests passed (`11.572s`), verifying `(3, 2304)` and `(5, 2304)` shapes, `initialize_from_loader`, momentum `λ=0.9` updates, strict `eval()`/`update=False` freezing, exact `L_div` (`1.0` identical, `0.0` orthogonal), non-zero finite gradients into `layer1` (`c1`) and `layer4` (`c4`), and GPU smoke test on real subsets: Fundus `F1` (`K=3`, `bank=(3, 2304)`, `L_div=0.870829`) and Prostate `BIDMC` (`K=5`, `bank=(5, 2304)`, `L_div=0.879216`).

## Phase 5 EA Verification Record
- **Date:** 2026-12-01
- **Command:** `python tests/test_phase5_ea.py`
- **Results:** 5/5 tests passed (`9.335s`), verifying `(B, 2048, 16, 16)` (Fundus) and `(B, 2048, 24, 24)` (Prostate) `F_hat` shapes, `V.sum(dim=1) == 1.0`, exact `L_cla` (`0.0` perfect, `(K-1)/K^2` uniform), strict gradient truncation (`L_cla.backward()` yields non-zero `ea.fc` gradients and zero/`None` encoder/bank gradients), finite modulation gradient flow, and GPU integration smoke test: Fundus `F1` (`F_hat=(3, 2048, 16, 16)`, `logits=(3, 2, 256, 256)`, `L_seg=0.7001`, `L_cla=0.2275`, `L_div=0.8571`) and Prostate `BIDMC` (`F_hat=(5, 2048, 24, 24)`, `logits=(5, 1, 384, 384)`, `L_seg=0.6296`, `L_cla=0.1602`, `L_div=0.8655`).

## Phase 6 IA & Full Dual-Attention Verification Record
- **Date:** 2026-12-01
- **Command:** `python tests/test_phase6_ia.py`
- **Results:** 4/4 tests passed (`53.317s`), verifying IA region map bounds (`m_f, m_b in [0, 0.5]`, `m_bd in [0, 1]`), `E=(B, 3, 256)`, `s=(B, H*W, 3)` (`sum == 1.0`), `pretrain` & `full` output shapes for Fundus `(B, 2, 256, 256)` and Prostate `(B, 1, 384, 384)`, DKB `eval()` freezing, EA `L_cla` gradient truncation, full `L_all` gradient flow (including `ia_oc` & `ia_od`), ablation flags (`use_dkb`, `use_ea`, `use_ia`), and AMP GPU sanity checks:
  - Fundus `F1` (`bs=8`): `pre_loss=0.6907`, `step1_all=1.4688`, `step2_all=1.7727 (seg=1.6641, cla=0.2066, div=0.8789)`, `peak_vram=1878.71 MB`
  - Prostate `BIDMC` (`bs=4`): `pre_loss=0.5560`, `step1_all=1.2030`, `step2_all=1.4852 (seg=1.3821, cla=0.1931, div=0.8379)`, `peak_vram=2230.11 MB`

## Phase 7A — Fundus 4-Fold LODO Reproduction (`src/train_lodo.py`)
- **Date:** 2026-12-01 to 2026-12-02
- **Split manifest:** `manifests/splits/fundus_lodo_splits.json`
- **Protocol:** 20 pretrain epochs (`lr=1e-3`) → DKB initialization on source `train` → 80 full epochs (`lr=1e-3` for full epochs 1–20, `2e-4` for 21–80; Adam; `α1=α2=0.1`; `λ=0.9`; `batch_size=8`; `seed=42`; AMP `True`; GPU `NVIDIA GeForce RTX 3050 6GB Laptop GPU`). Best checkpoint selected by source `val mean_dice`; evaluated strictly once on held-out target `test`.
- **Commands:**
  - `python src/train_lodo.py --task fundus --fold F1 --seed 42 --batch-size 8 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/fundus/F1`
  - `python src/train_lodo.py --task fundus --fold F2 --seed 42 --batch-size 8 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/fundus/F2`
  - `python src/train_lodo.py --task fundus --fold F3 --seed 42 --batch-size 8 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/fundus/F3`
  - `python src/train_lodo.py --task fundus --fold F4 --seed 42 --batch-size 8 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/fundus/F4`
  - `python src/aggregate_lodo.py --task fundus --runs-dir runs/phase7_lodo/fundus`

| Fold (Target) | Sources | Best Ep (Val Mean Dice) | Test OC Dice | Test OD Dice | Test Mean Dice | Test OC ASD (px) | Test OD ASD (px) | Empty Preds (OC/OD) | Runtime (s) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **F1** (`Drishti-GS`) | F2, F3, F4 | 51 (`0.918477`) | 0.852475 | 0.947848 | 0.900162 | 4.926542 | 2.967053 | 0 / 0 | 4796.35 | 2123.03 |
| **F2** (`RIM-ONE-r3`) | F1, F3, F4 | 97 (`0.926698`) | 0.783581 | 0.896339 | 0.839960 | 10.448701 | 4.859116 | 1 / 0 | 4751.32 | 2123.03 |
| **F3** (`REFUGE train`) | F1, F2, F4 | 47 (`0.925300`) | 0.842021 | 0.937475 | 0.889748 | 3.527364 | 2.854453 | 0 / 0 | 3489.36 | 2122.16 |
| **F4** (`REFUGE val`) | F1, F2, F3 | 97 (`0.918067`) | 0.796347 | 0.920610 | 0.858478 | 3.722412 | 2.843183 | 0 / 0 | 3467.27 | 2122.16 |
| **4-Fold Avg ± Std (ddof=0)** | — | — | **0.8186 ± 0.0292** | **0.9256 ± 0.0195** | **0.8721 ± 0.0241** | **5.66 ± 2.82** | **3.38 ± 0.85** | **1 / 0** | **16504.30** | **2123.03** |

- **Notes & Protocol Deviations:**
  - Zero predicted cup-outside-disc nesting violations (`0` images, `0` px) across all 4 test sets (`271` total test images).
  - One F2 test sample (`F2_S-8-R`) produced an empty OC mask, incurring a `362.04 px` image-diagonal ASD penalty.
  - Paper Table II reports `OC Dice 85.17±3.04%`, `OD Dice 93.77±1.63%`, `OC ASD 10.94±3.17 [mm]`, `OD ASD 8.73±2.11 [mm]`. ASD values are not directly comparable in absolute units because our implementation computes 2D boundary distance in `256×256` pixels (fundus photographs lack physical mm spacing), whereas the paper's Table II lists `[mm]`. Differences in Dice may reflect minimal flip-only augmentations (no color/scale/rotation jitter, notably affecting bright `F4` images), AMP, and documented `2304→2048` EA + dual-channel IA implementation choices.

## Phase 7B — Prostate MRI 6-Fold LODO Reproduction (`src/train_lodo.py`)
- **Date:** 2026-12-02 to 2026-12-03
- **Split manifest:** `manifests/splits/prostate_lodo_splits.json` (`seed=42`, patient/case-level `round(0.2 * N)` val / 80% test)
- **Protocol:** 20 pretrain epochs (`lr=1e-3`) → DKB initialization on source `train` → 80 full epochs (`lr=1e-3` for full epochs 1–20, `2e-4` for 21–80; Adam; `α1=α2=0.1`; `λ=0.9`; `batch_size=4`; `seed=42`; AMP `True`; GPU `NVIDIA GeForce RTX 3050 6GB Laptop GPU`). Best checkpoint selected by target 20% `val case_dice` (no gradients/DKB updates); evaluated strictly once on held-out 80% target `test` cases.
- **Commands:**
  - `python src/train_lodo.py --task prostate --fold BIDMC --seed 42 --batch-size 4 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/prostate/BIDMC`
  - `python src/train_lodo.py --task prostate --fold BMC --seed 42 --batch-size 4 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/prostate/BMC`
  - `python src/train_lodo.py --task prostate --fold HK --seed 42 --batch-size 4 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/prostate/HK`
  - `python src/train_lodo.py --task prostate --fold I2CVB --seed 42 --batch-size 4 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/prostate/I2CVB`
  - `python src/train_lodo.py --task prostate --fold RUNMC --seed 42 --batch-size 4 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/prostate/RUNMC`
  - `python src/train_lodo.py --task prostate --fold UCL --seed 42 --batch-size 4 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --resume --output-dir runs/phase7_lodo/prostate/UCL`
  - `python src/aggregate_lodo.py --task prostate --runs-dir runs/phase7_lodo/prostate`

| Fold (Target) | Paper Domain | Best Ep (Val Case Dice) | Test Cases / Slices | Test Case Dice | Test Slice Dice | Test Case ASD (px) | Test Slice ASD (px) | Empty Pred Slices | Runtime (s) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BIDMC** | Domain 5 | 23 (`0.845261`) | 10 / 216 | 0.824180 | 0.712235 | 31.379935 | 28.887599 | 8 | 16575.95 | 2242.89 |
| **BMC** | Domain 2 | 35 (`0.892368`) | 24 / 305 | 0.896640 | 0.862768 | 4.329108 | 4.478089 | 0 | 14682.08 | 2242.89 |
| **HK** | Domain 6 | 29 (`0.865012`) | 10 / 133 | 0.858062 | 0.790111 | 7.297170 | 9.048605 | 1 | 16288.58 | 2242.89 |
| **I2CVB** | Domain 3 | 40 (`0.881589`) | 15 / 369 | 0.814411 | 0.801106 | 5.870872 | 5.679459 | 0 | 13501.11 | 2242.89 |
| **RUNMC** | Domain 1 | 57 (`0.882681`) | 24 / 347 | 0.910602 | 0.879447 | 5.659317 | 5.511276 | 1 | 14287.59 | 2242.89 |
| **UCL** | Domain 4 | 83 (`0.909362`) | 10 / 135 | 0.886965 | 0.840962 | 7.456191 | 8.070879 | 1 | 16768.15 | 2242.89 |
| **6-Fold Avg ± Std (ddof=0)** | — | — | — | **0.8651 ± 0.0361** | **0.8144 ± 0.0555** | **10.33 ± 9.47** | **10.28 ± 8.47** | **11 total** | **92103.46** | **2242.89** |

- **Notes & Protocol Deviations:**
  - Target validation protocol disclosure: `20%` target validation cases were used exclusively for checkpoint selection (zero gradients, zero DKB updates); `80%` target test cases remained untouched until final evaluation.
  - Paper Table III reports `RUNMC 91.07%`, `BMC 89.45%`, `I2CVB 85.88%`, `UCL 90.82%`, `BIDMC 90.78%`, `HK 90.86%`, mean `89.81 ± 1.84%` Dice and `0.59 ± 0.22 [mm]` ASD. `RUNMC` (`91.06%`) and `BMC` (`89.66%`) match Table III closely; lower Dice on `BIDMC` (`82.42%`) and `I2CVB` (`81.44%`) and higher pixel ASD on `BIDMC` (`31.38 px`) reflect: (a) 2D pixel ASD at `384×384` vs physical `[mm]` ASD in Table III, (b) `543.06 px` diagonal ASD penalty on empty apex/base slice predictions (`8` slices in `BIDMC`, `1` each in `HK`, `RUNMC`, `UCL`), (c) early checkpoint selection on small 2-case validation subsets (`BIDMC` ep 23, `HK` ep 29), and (d) minimal flip-only augmentations.

## Phase 8 — Multi-Fold Ablation Retraining (Skipped per User Decision)
- **Date:** 2026-12-03
- **Status:** Skipped per explicit user instruction (multi-fold baseline / `+DKB+EA` retraining deferred due to local RTX 3050 compute/time constraints after `30.17` GPU hours across 10 full LODO folds). Replaced by zero-training Intrinsic Attention coarse-vs-final analysis in Phase 9.

## Phase 9 — Dissertation Visualizations & Final Reporting
- **Date:** 2026-12-03
- **Status:** Complete
- **Scripts & Outputs:**
  - `scripts/eval/check_ia_coarse_vs_final.py` -> `runs/phase7_lodo/ia_coarse_vs_final.json` (executed on CUDA; verified `final_logits` within `< 1e-5` of saved `test_results.json` across all 10 folds).
  - `scripts/eval/generate_figures.py` -> 300-DPI PNGs under `figures/`:
    - `figures/qualitative_overlays.png` (median unseen test overlays across all 4 Fundus + 6 Prostate domains)
    - `figures/ia_refinement.png` (`F1_gdrishtiGS_001`, `F4_V0055`, `HK Case42 z=3`, `RUNMC Case04 z=18` coarse vs. final probability heatmaps & ROI contours)
    - `figures/tsne_features.png` (2D t-SNE of raw `c4` vs. EA-modulated `F_hat` for 4 Fundus domains [`F1` model, `n=201`] and 6 Prostate domains [`BIDMC` model, `n=240`])
    - `figures/failure_cases.png` (`F2_S-8-R`, `F1_ndrishtiGS_096`, `BIDMC Case02 z=17`, `BIDMC Case00 z=36` unseen test failures)
  - Visual inspection completed via image viewer on all 4 generated PNGs; layout, domain filtering, and failure captions verified clean.
  - Final report written to `docs/dissertation_report.md` (excludes parameter counts and inference latency benchmarks per user boundary).
- **Zero-Training IA Coarse vs. Final Summary (`final - coarse`):**
  - Fundus 4-fold aggregate: OC Dice `81.63% -> 81.86%` (`+0.23%`), OD Dice `92.46% -> 92.56%` (`+0.09%`), Mean Dice `87.05% -> 87.21%` (`+0.16%`), Mean ASD `4.55 -> 4.52 px` (`-0.035 px`).
  - Prostate 6-fold aggregate: Case Dice `86.50% -> 86.51%` (`+0.01%`), Slice Dice `81.39% -> 81.44%` (`+0.06%`), Case ASD `10.56 -> 10.33 px` (`-0.228 px`), Slice ASD `10.59 -> 10.28 px` (`-0.308 px`); largest fold-level ASD improvement on `BMC` (`5.63 -> 4.33 px`, `-1.301 px`), rescuing empty slice `Case29 z=26` (`0.00% -> 4.22%`), and largest single-slice gain on `HK Case42 z=3` (`26.39% -> 44.88%`, `+18.50%`).
