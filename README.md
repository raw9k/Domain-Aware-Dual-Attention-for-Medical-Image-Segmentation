# Domain-Aware Medical Image Segmentation — Dissertation

## Research objective
Reproduce the 2023 IEEE JBHI method **“Domain-Aware Dual Attention for Generalized Medical Image Segmentation on Unseen Domains”** on two medical image segmentation tasks under domain shift:

1. **Retinal fundus:** optic disc (OD) and optic cup (OC) segmentation across four domains.
2. **Prostate MRI:** prostate segmentation across six domains.

The central setting is **domain generalization**. For each LODO fold, one domain is held out as an unseen target and the remaining domains provide labelled source training data.

## Repository structure

```text
medical-image-segmentation/
├── AGENTS.md
├── README.md
└── docs/
    ├── research_context.md
    ├── paper_analysis.md
    ├── research_decisions.md
    ├── roadmap.md
    ├── dataset_documentation.md
    └── experiment_log.md
```

## Current status
- Phase 0: research specification and paper audit — decisions approved; documentation being finalized.
- Phase 1: dataset audit and provenance verification — next.
- No implementation code or model training has started.

## Approved high-level protocol
- Reproduce the primary paper before proposing novel extensions.
- Keep fundus and prostate tasks separate.
- Use separate task-specific models and LODO experiments.
- Fundus preprocessing: begin from original images/masks; reproduce OD-centred ROI cropping to 800×800 using the paper's simple U-Net procedure, then resize to 256×256.
- Prostate MRI: use the supplied preprocessed NIfTI data provisionally, after verifying dimensions, case identity, and prostate-containing slice selection.
- Prostate target-domain split: patient/case-level 20% validation and 80% test. The validation cases are used for checkpoint selection only; the test cases remain untouched until final evaluation.
- Fundus labels: joint two-channel multi-label prediction, channel 0 OC and channel 1 OD, independent sigmoid outputs and BCE supervision. This is an approved implementation decision informed by the cited DoFE implementation; it is not explicitly specified in the primary paper.

## Important distinction
Every project statement must be classified as a paper fact, user-confirmed decision, implementation choice, observed local-data fact, or unresolved question. See `docs/research_decisions.md`.

## Immediate next step
Complete Phase 1 dataset audit without modifying source data. Verify provenance and inventory the local fundus and prostate datasets, then present findings before preprocessing.
