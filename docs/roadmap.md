# Dissertation Roadmap

## Phase 0 — Research Specification and Paper Audit
**Status:** Decisions approved; close after documentation consistency check.

Deliverables:
- Primary paper method summary.
- Research scope and DG/LODO protocol.
- Decision register with status/date.
- Explicit list of unresolved details.

Exit criteria:
- Five decisions in `research_decisions.md` recorded accurately.
- No contradictory protocol statements.
- No implementation code started prematurely.

## Phase 1 — Dataset Audit and Provenance Verification
**Status:** NEXT

Audit only; do not modify source data.

### Fundus audit
- Inventory the four local domains: Drishti-GS, RIM-ONE-r3, REFUGE training, REFUGE validation.
- Verify file counts, extensions, dimensions, colour channels, image-mask pairing, duplicate/corrupt files.
- Inspect mask pixel values and infer candidate label semantics only with evidence.
- Identify whether local masks encode cup/disc as nested labels, separate masks, or another convention.
- Verify patient/image IDs and current local train/test partitions.
- Trace the provenance of original images and any existing ROI folders.
- Locate/verify the simple U-Net crop procedure and any required weights.
- Produce a manifest; do not crop or resize during this phase.

### Prostate audit
- Inventory six domains: BIDMC, BMC, HK, I2CVB, RUNMC, UCL.
- Inspect NIfTI shape, affine, orientation, voxel spacing, data type, intensity range, mask values, and image-mask alignment.
- Identify patient/case IDs and verify no case leakage between subsets.
- Determine which slices contain prostate foreground and compare with the paper's selection description.
- Verify local provenance and whether the data are already resampled to 384×384 in-plane.
- Produce a case-level manifest.

### Phase 1 outputs
- Dataset audit report.
- File-level and case-level manifests.
- Provenance status per domain.
- Data quality issue list.
- Proposed split manifest strategy, including fixed seed and exact IDs.
- User review before preprocessing.

## Phase 2 — Preprocessing Pipeline
Begin only after Phase 1 audit and approval.
- Implement deterministic, reproducible preprocessing.
- Fundus: OD-centred ROI crop 800×800, then resize 256×256.
- Prostate: verify/use supplied preprocessed NIfTI; preserve case-level split and select prostate-containing axial slices according to documented rule.
- Define normalization and augmentation.
- Save derived data separately; never overwrite raw inputs.
- Validate visual overlays and masks.

## Phase 3 — Baseline Segmentation
- Implement task-specific baseline(s) and confirm data pipeline.
- Establish metric code and sanity checks.
- Do not claim paper reproduction at this stage.

## Phase 4 — Domain Knowledge Bank
- Implement the paper's DKB construction, update rule, and divergence.
- Verify dimensions, update timing, and inference freezing.
- Add unit tests for shapes and updates.

## Phase 5 — Extrinsic Attention
- Implement EA from the paper.
- Verify domain weighting, loss, gradient truncation, and residual modulation.

## Phase 6 — Intrinsic Attention
- Implement IA from the paper.
- Explicitly resolve fundus two-channel integration while preserving the approved OC/OD output contract.
- Verify region maps, boundary construction, attention dimensions, and coarse/final predictions.

## Phase 7 — Full LODO Reproduction
- Run every fundus LODO fold and every prostate LODO fold.
- Use approved split manifests.
- Keep target test cases untouched until final evaluation.
- Save checkpoints, logs, predictions, and metrics.

## Phase 8 — Ablation and Statistical Analysis
Only after full reproduction:
- Evaluate DKB, EA, and IA contributions using paper-aligned ablations.
- Reproduce statistical tests only where details and data support them.
- Record deviations and uncertainty.

## Phase 9 — Dissertation Reporting
- Report per-domain and per-fold metrics.
- Explain target validation use transparently.
- Compare with paper results only when protocols are sufficiently comparable.
- Discuss limitations, reproducibility gaps, and any future extension separately.
