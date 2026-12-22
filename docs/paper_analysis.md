# Primary Paper Analysis

## Source
Huilin Lai et al., **“Domain-Aware Dual Attention for Generalized Medical Image Segmentation on Unseen Domains,”** IEEE Journal of Biomedical and Health Informatics, 2023.

This file records the primary paper's method and experimental settings. Where the paper is incomplete, the gap is stated rather than silently filled.

## 1. Problem setting
The method targets domain generalization: labelled source domains are used for training, while a target domain is held out as unseen. The method does not rely on target-domain training data or test-time adaptation.

## 2. Overall architecture
- DeepLabv3+ encoder-decoder backbone.
- Domain Knowledge Bank (DKB) stores domain-specific feature representations.
- Extrinsic Attention (EA) addresses inter-domain distribution shift.
- Intrinsic Attention (IA) refines representations using pixel/region relationships.
- The bank is updated during training and fixed for inference.

## 3. Domain Knowledge Bank
Paper-described construction:
1. Concatenate features from the first and last encoder layers.
2. Bilinearly upsample the last-layer feature to align spatial dimensions.
3. Spatially average and dataset-average features for each source domain.
4. Compare domain representations using pairwise cosine-similarity divergence.
5. Update the bank using a running update with momentum λ = 0.9.

The exact implementation tensor dimensions must be checked against the paper architecture and official code where available.

## 4. Extrinsic Attention
Paper-described elements:
- Apply global average pooling to multiple encoder blocks.
- Concatenate pooled representations.
- Use a fully connected layer and softmax to produce source-domain weights.
- Train domain prediction with MSE against the domain label.
- Truncate/stop the gradient before the fully connected layer as described by the paper.
- Use the domain weights to form a bank-weighted feature representation A.
- Apply a residual feature modulation of the form `F × A + F`.

Do not infer unspecified channel dimensions or layer counts.

## 5. Intrinsic Attention
Paper-described elements:
- Derive a coarse foreground probability map `m ∈ R^(1×H×W)`.
- Obtain foreground and background maps using a threshold of 0.5.
- Construct a boundary map using morphology and Gaussian filtering.
- Form three region embeddings.
- Compute pixel-to-region attention using softmax.
- Concatenate/refine features and produce a final sigmoid segmentation prediction.

**Fundus-specific implementation caution:** the primary paper describes a single-channel foreground map in the IA formulation, while the approved fundus output has two channels (OC and OD). The exact way to apply IA independently or jointly to these two maps must be specified in the implementation design and shape-checked. Do not silently treat this as settled by the paper.

## 6. Loss
The paper specifies:

`L_seg = BCE(coarse_prediction, y) + BCE(final_prediction, y)`

and

`L_all = L_seg + α1 L_cla + α2 L_div`

with `α1 = α2 = 0.1`.

Confirm exact tensor reductions and the implementation of the divergence term during implementation audit; do not invent details not present in the source.

## 7. Training and implementation settings reported
- Framework: PyTorch.
- Hardware reported: NVIDIA GTX 1080Ti.
- Pretrain backbone: 20 epochs.
- Train whole network: 80 epochs.
- Optimizer: Adam.
- Learning rate: 1e-3 initially; 2e-4 for the final 60 epochs of whole-network training.
- Fundus batch size: 8, input 256×256.
- Prostate batch size: 4, input 384×384.
- Normalize by subtracting mean and dividing by standard deviation.
- Bank momentum λ = 0.9.
- Loss weights α1 = α2 = 0.1.

These are paper-reported settings, not proof that every omitted implementation detail is known.

## 8. Preprocessing and evaluation protocol reported
### Fundus
- Use a simple U-Net to crop an OD-centred region to 800×800.
- Resize the crop to 256×256.
- Train/validation/testing partition follows the cited DoFE reference [14].
- The paper evaluates OD and OC separately and reports their metrics separately.

The exact label encoding/model output arrangement is not clearly spelled out in the primary paper. The cited DoFE reference implementation uses two output channels for cup and disc, with separate sigmoid probabilities. This informs the approved fundus representation recorded in `research_decisions.md`.

### Prostate MRI
- Resize each case to 384×384 in the axial plane.
- Select slices containing prostate areas.
- Use all prostate-containing slices from source domains for training.
- Split the target domain at patient-case level into 20% validation and 80% test.

The paper does not clearly specify how the target validation subset is used. The dissertation's checkpoint-selection rule is a separate approved implementation decision.

### LODO
For each task, hold one domain out as the unseen target and use the remaining domains as source domains. Run all folds independently for each task.

## 9. Metrics
The paper reports:
- Dice (higher is better).
- Average Surface Distance (ASD; lower is better).

The following details still require source/code verification or an explicit implementation decision:
- 2D versus 3D ASD for prostate.
- Physical spacing handling.
- Empty-mask handling.
- Per-image, per-case, or pooled aggregation.
- Whether fold summaries are macro-averaged.
- Thresholding and post-processing details.

## 10. Architecture details not fully specified
Verify in the paper, cited references, supplementary material, and official implementation before choosing:
- DeepLabv3+ encoder/backbone variant.
- Output stride.
- ASPP rates and channel widths.
- Decoder dimensions.
- Exact placement of EA and IA.
- MRI input channel handling.
- Exact implementation of DKB divergence and tensor shapes.
- How fundus two-channel predictions interface with IA's single-channel foreground-map formulation.

If a detail remains unavailable, document it as an implementation choice with rationale and keep it fixed across comparable experiments.
