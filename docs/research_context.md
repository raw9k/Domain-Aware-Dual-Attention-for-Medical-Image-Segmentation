# Research Context

## 1. Research problem
Medical image segmentation models can perform well on the domains represented during training but degrade when evaluated on images acquired using different scanners, imaging protocols, institutions, or populations. These differences create **domain shift**.

This dissertation studies generalization across unseen medical imaging domains, using the method in:

**Huilin Lai et al., “Domain-Aware Dual Attention for Generalized Medical Image Segmentation on Unseen Domains,” IEEE Journal of Biomedical and Health Informatics, 2023.**

## 2. Domain generalization setting
- **Source domains:** labelled domains available during training.
- **Target domain:** a domain held out from source training.
- **Domain generalization (DG):** learn from source domains and generalize to an unseen target domain without using target-domain training data or test-time adaptation.
- **LODO:** repeat the experiment, holding out each domain in turn.

The dissertation reproduces the primary paper's DG setting. The approved prostate validation protocol uses a target-domain validation subset for checkpoint selection; this must be disclosed accurately and must not be described as fully target-blind model selection.

## 3. Tasks and datasets
### Retinal fundus
Segment:
- Optic disc (OD)
- Optic cup (OC)

Four domains:
1. Drishti-GS
2. RIM-ONE-r3
3. REFUGE training
4. REFUGE validation

The local folders and counts are provisional observations pending provenance verification.

### Prostate MRI
Segment the prostate in six domains:
1. BIDMC
2. BMC
3. HK
4. I2CVB
5. RUNMC
6. UCL

Supplied NIfTI data are provisionally treated as working inputs. Verify case identity, image geometry, labels, and slice-selection procedure before accepting them as protocol-compliant.

## 4. Research questions
1. How well does the domain-aware dual-attention method generalize to an unseen fundus domain?
2. How well does it generalize to an unseen prostate MRI domain?
3. How does performance vary across LODO folds?
4. How do Domain Knowledge Bank, Extrinsic Attention, and Intrinsic Attention contribute to generalization? (Ablations follow successful reproduction.)
5. Which implementation details must be fixed because the paper does not fully specify them?

## 5. Scope and boundaries
- Reproduce the primary paper first.
- Do not combine fundus and prostate datasets into one model or one LODO protocol.
- Do not introduce a novel method until the baseline reproduction is complete and the user explicitly approves the extension.
- Do not use target test data for training, checkpoint selection, hyperparameter tuning, or preprocessing choices.
- The unrelated unsupervised domain adaptation paper is out of scope and must not be used.

## 6. Terminology
- **Inter-domain variation:** differences between datasets/domains.
- **Intra-domain variation:** appearance variation within a domain.
- **Domain Knowledge Bank:** memory of domain-specific representations used by the method.
- **Extrinsic Attention (EA):** attention mechanism intended to address inter-domain distribution differences.
- **Intrinsic Attention (IA):** attention mechanism intended to model/refine within-image or intra-domain region relationships.
