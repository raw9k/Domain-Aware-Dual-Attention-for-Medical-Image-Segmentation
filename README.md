# Domain-Aware Dual Attention for Medical Image Segmentation

This repository contains a dissertation reproduction of Lai et al., “Domain-Aware Dual Attention for Generalized Medical Image Segmentation on Unseen Domains” (IEEE JBHI, 2023). The study evaluates domain generalization with leave-one-domain-out (LODO) experiments on retinal fundus photographs and prostate MRI.

The paper PDF included in this repository is [`Domain_Aware_Dual_Attention_for_Generalized_Medical_Image_Segmentation.pdf`](Domain_Aware_Dual_Attention_for_Generalized_Medical_Image_Segmentation.pdf). Project decisions, implementation details, experiment records, and the detailed reproduction report are in [`docs/`](docs/).

## Tasks and domains

| Task | Domains | Segmentation target | Model input |
|---|---|---|---|
| Retinal fundus | Drishti-GS (`F1`), RIM-ONE-r3 (`F2`), REFUGE training (`F3`), REFUGE validation (`F4`) | Optic cup (OC) and optic disc (OD) | RGB, `256 × 256` |
| Prostate MRI | BIDMC, BMC, HK, I2CVB, RUNMC, UCL | Whole prostate | Axial slices, `384 × 384` |

Each task has its own model and LODO folds. A fold holds one domain out as the target and trains on the other domains. The implemented network uses a ResNet-50 DeepLabv3+ backbone with the Domain Knowledge Bank, Extrinsic Attention, and Intrinsic Attention modules.

## Research protocol

- **Fundus output:** two independent sigmoid channels trained with binary cross-entropy. Channel 0 is OC and channel 1 is OD. Intrinsic Attention is applied separately to the two channels.
- **Fundus partitions:** source-domain `train` images are used for training; source-domain `test` images form the validation pool; the held-out domain’s `test` images are reserved for final evaluation.
- **Prostate partitions:** split target cases by patient/case, never by slice, with seed `42`. The target 20% validation cases are used only for checkpoint selection. The remaining 80% target test cases are held out until final evaluation.
- **Evaluation:** predictions use a `0.5` probability threshold. The implementation reports Dice and symmetric 2D average surface distance (ASD) in pixels. See [`docs/research_decisions.md`](docs/research_decisions.md) for the full protocol and implementation choices.

The prostate validation cases do influence checkpoint selection, so the protocol is source-domain training with target-domain validation-based checkpoint selection; it is not fully target-blind model selection. The project also records deviations from paper details. Read the [research decisions](docs/research_decisions.md) and [reproduction report](docs/dissertation_report.md) before interpreting comparisons with the paper.

## Repository layout

```text
.
├── docs/                 Research context, decisions, experiment log, and report
├── figures/              Dissertation figures
├── scripts/
│   ├── audit/            Dataset inventory and provenance checks
│   ├── eval/             Result analysis and figure generation
│   └── preprocess/       Data preparation and LODO split generation
├── src/
│   ├── datasets/         Fundus and prostate dataset loaders
│   ├── metrics/          Dice and ASD metrics
│   ├── models/           Backbone and attention modules
│   ├── train_baseline.py Short baseline pipeline check
│   ├── train_lodo.py     Full LODO trainer
│   └── aggregate_lodo.py Aggregate fold results
├── tests/                Component and pipeline checks
└── runs/                 Lightweight logs and results; checkpoints stay local
```

## Data and local files

Dataset files, processed arrays, split manifests, and trained checkpoints are not included in Git. Place the supplied inputs in the paths expected by the scripts:

```text
Data/
├── Fundus-doFE/Fundus/   Fundus images, masks, and supplied ROIs
└── Processed_data_nii/   Prostate NIfTI volumes and segmentation masks
```

The audit scripts write manifests under `manifests/`. Preprocessing writes derived arrays under `data/processed/`, and split generation writes LODO JSON files under `manifests/splits/`. These local data and manifest folders are ignored by Git. Large `.pt`, `.pth`, and `.ckpt` model files and Python cache files are ignored as well; keep checkpoints backed up separately if they need to be preserved.

## Reproduction workflow

Run commands from the repository root. The scripts use the paths above and do not accept custom data-root arguments.

### 1. Audit the supplied data

```bash
python scripts/audit/audit_fundus.py
python scripts/audit/audit_prostate.py
```

Review the generated manifests and audit summaries before preprocessing. Audit outputs are local and are not committed.

### 2. Preprocess and create split manifests

```bash
python scripts/preprocess/preprocess_fundus.py
python scripts/preprocess/preprocess_prostate.py
python scripts/preprocess/create_splits.py
```

The approved fundus inputs are the supplied `800 × 800` ROI crops resized to `256 × 256`. Prostate masks are binarized with `mask > 0`; prostate-containing axial slices are extracted at `384 × 384`. The split script writes the case-level prostate LODO validation/test assignments using seed `42`.

### 3. Run a LODO fold

Fundus example:

```bash
python src/train_lodo.py --task fundus --fold F1 --seed 42 --batch-size 8 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --output-dir runs/phase7_lodo/fundus/F1
```

Prostate example:

```bash
python src/train_lodo.py --task prostate --fold BIDMC --seed 42 --batch-size 4 --pretrain-epochs 20 --full-epochs 80 --use-dkb --use-ea --use-ia --output-dir runs/phase7_lodo/prostate/BIDMC
```

Use `--resume` to continue a run from its saved state. The trainer writes checkpoints and run outputs to the requested output directory; checkpoint files are ignored by Git.

### 4. Aggregate fold results

```bash
python src/aggregate_lodo.py --task fundus --runs-dir runs/phase7_lodo/fundus
python src/aggregate_lodo.py --task prostate --runs-dir runs/phase7_lodo/prostate
```

Run the command once the folds for that task are present. Fundus fold IDs are `F1`–`F4`; prostate fold IDs are `BIDMC`, `BMC`, `HK`, `I2CVB`, `RUNMC`, and `UCL`.

## Reported experiment status

The experiment log records all four fundus and all six prostate full LODO folds as completed. Across folds, reported mean Dice is `81.86 ± 2.92%` for OC and `92.56 ± 1.95%` for OD. Prostate case Dice is `86.51 ± 3.61%` and slice Dice is `81.44 ± 5.55%`. ASD is reported in pixels and should not be compared numerically with physical-distance values in millimeters without a spacing-aware conversion.

See [`docs/experiment_log.md`](docs/experiment_log.md) for per-fold settings and results, and [`docs/dissertation_report.md`](docs/dissertation_report.md) for analysis and limitations.

## Software environment

The recorded experiments used Python `3.12.4`, PyTorch `2.6.0+cu124`, CUDA, and an NVIDIA GeForce RTX 3050 Laptop GPU. The report lists the other package versions. This repository does not currently include a dependency lock file; choose a compatible PyTorch/CUDA setup for the machine where the scripts will run.

## Reproducibility and project notes

- Keep fundus and prostate data, models, and LODO results separate.
- Preserve exact IDs and split manifests; do not split prostate slices from the same case across partitions.
- Do not use held-out target test data for training, tuning, or checkpoint selection.
- Record the command, seed, environment, split manifest, checkpoint rule, and deviations for each run.
- The Phase 8 multi-fold ablation retraining was skipped per the documented user decision; the Phase 9 analysis includes a zero-training Intrinsic Attention coarse-versus-final comparison.

See [`AGENTS.md`](AGENTS.md) for the project’s detailed research and data-integrity rules.
