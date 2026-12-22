# Instructions for Codex — Medical Image Segmentation Dissertation

## Project objective
Reproduce the method in **“Domain-Aware Dual Attention for Generalized Medical Image Segmentation on Unseen Domains”** (Huilin Lai et al., IEEE JBHI, 2023) for:
1. Retinal fundus optic disc (OD) and optic cup (OC) segmentation across four domains.
2. Prostate MRI segmentation across six domains.

The research setting is **domain generalization**: train on labelled source domains and evaluate on a held-out, unseen target domain using Leave-One-Domain-Out (LODO). Do not use target test data for training, model selection, preprocessing decisions, or tuning.

## Mandatory reading order
Before any task, read:
1. `README.md`
2. `docs/research_context.md`
3. `docs/research_decisions.md`
4. `docs/paper_analysis.md`
5. `docs/dataset_documentation.md`
6. `docs/roadmap.md`
7. `docs/experiment_log.md`

## Non-negotiable working rules
- Work in **one phase at a time**. Do not jump ahead.
- Do not begin implementation or training until the current phase's entry criteria are satisfied.
- Do not silently choose missing architecture details, preprocessing rules, split rules, metric definitions, or hyperparameters.
- Distinguish explicitly between:
  - **Paper-specified fact**
  - **User-confirmed decision**
  - **Implementation choice**
  - **Observed local-data fact**
  - **Unresolved question**
- If a detail is unspecified by the paper and cited/official sources cannot resolve it, propose a scientifically defensible implementation choice, explain the rationale and consequences, and obtain user confirmation when it changes the research protocol.
- Never present an implementation choice as though it were specified by the paper.
- Keep all decisions and evidence in the Markdown files. Update relevant documentation when a decision is confirmed.
- Preserve reproducibility: record seeds, exact case/image IDs, split manifests, package versions, configuration files, checkpoints, and command lines.
- Use Python and PyTorch unless the user explicitly changes this.
- Do not make environment-altering recommendations without first asking for the relevant environment output.
- Avoid unnecessary code comments; keep code modular and readable.
- Do not fabricate dataset provenance, paper results, citations, experiment outcomes, or file paths.
- Never use or refer to the unrelated paper **“Adaptive Entropy Regularization for Unsupervised Domain Adaptation in Medical Image Segmentation.”** It is out of scope and must not appear in project documentation, code, experiments, or the research rationale.

## Current phase and permissions
Current status: **Phase 0 — Research Specification and Paper Audit is ready for closure after this documentation update.** The five research decisions listed in `docs/research_decisions.md` have been approved. No implementation code or model training has started.

The next phase is **Phase 1 — Dataset Audit and Provenance Verification**. Start with inspection and reporting only. Do not preprocess, rename, overwrite, or delete source data during the audit.

## Current task for Codex
1. Read all required files.
2. Check the documentation for internal consistency.
3. Confirm that the approved decisions and their status are recorded accurately.
4. Begin Phase 1 only: inspect local dataset directory structure, file counts, formats, dimensions, mask values, patient/case identifiers, and metadata.
5. Produce an audit report and proposed manifests. Do not alter source files.
6. Flag every uncertain provenance or split issue rather than guessing.
7. Present findings before making any irreversible or protocol-changing decision.

## Data integrity and evaluation rules
- Keep fundus and prostate experiments separate.
- Use separate task-specific models/configurations; do not force identical input dimensions or preprocessing.
- LODO is performed independently within each task.
- Prostate splits must be patient/case-level, never slice-level.
- The prostate target-domain 20% validation cases may be used only for validation-based checkpoint selection under the approved protocol. They must not contribute gradients or Domain Knowledge Bank updates.
- The prostate target-domain 80% test cases remain untouched until final evaluation.
- Save split manifests with exact IDs and a fixed seed before training.
- Any preprocessing fit parameters must be derived from permitted training data only, unless the paper explicitly defines otherwise.

## Fundus output contract
The approved fundus representation is a **joint two-channel multi-label output**:
- Channel 0: OC probability map.
- Channel 1: OD probability map.
- Independent sigmoid probabilities; binary cross-entropy supervision for each channel.
- The cup is anatomically contained within the disc. Check and report violations; do not silently alter predictions or ground truth.
- The primary paper's Intrinsic Attention description uses a single-channel foreground probability map. The implementation must explicitly define how this module is applied to the two output channels. Do not assume or code a solution without documenting the mapping and verifying tensor shapes against the paper.

## Expected outputs from each phase
- Keep `docs/experiment_log.md` current.
- Save machine-readable manifests/configs alongside results.
- Report exact commands, software versions, hardware, seeds, and deviations.
- Do not claim reproduction success until all planned LODO folds and required metrics have completed.
