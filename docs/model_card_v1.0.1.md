# Model card: RetinaVessel AI Lite Robust seed-42 candidate

## Model identity

| Field | Value |
|---|---|
| Release | `v1.0.1` |
| Model ID | `lite_robust_seed42_candidate` |
| Architecture | depthwise-separable Lite U-Net |
| Parameters | 236,156 |
| Checkpoint bytes | 1,000,575 |
| Checkpoint SHA-256 | `b48e12f1e17c7434f14b2adf51b2aac976b7a07b007049d7463eac34fa567395` |
| Training seed | 42 |
| Input | RGB fundus photograph at native resolution |
| Inference | 384-pixel tiles, 64-pixel overlap |
| Default threshold | 0.5 |
| Output | binary vessel mask or red vessel overlay |

The checkpoint is the application demonstration artifact. The research model
selection was performed at configuration level over seeds 7, 42 and 123; the
seed-42 checkpoint was not selected because it happened to score highest on
the official test or external datasets.

## Intended use

The model is intended for reproducible retinal-vessel segmentation research,
method comparison, educational demonstrations and visualization of vessel
masks on fundus photographs. It is not validated or authorized for diagnosis,
treatment, triage, screening decisions, autonomous clinical measurements or
patient-facing use.

## Training data and procedure

Training used the original FIVES release and the frozen development split
defined in `splits/fives_seed42.json`. The training configuration used
patch-based native-resolution sampling and mild training-only blur, contrast,
brightness and noise degradations. The official 200-image FIVES test partition
was not used for optimization or checkpoint selection. The checkpoint stopped
after 15 completed epochs under a 30-epoch maximum and patience of five; its
best validation epoch was 10 with validation Dice 0.8452.

FIVES is distributed by its creators under CC BY 4.0. Users must retain the
dataset creators' attribution and citation requirements. No FIVES, HRF or
CHASE_DB1 images are included in this release.

## Evaluation

All figures below are frozen results from the repository provenance. Metrics
are field-of-view restricted. The external datasets were evaluated without
fine-tuning.

### Attached checkpoint

| Dataset | Images | Mean Dice | 95% CI | Mean clDice | Thin-centreline recall |
|---|---:|---:|---:|---:|---:|
| FIVES official test | 200 | 0.8097 | 0.7886–0.8284 | 0.8194 | 0.3254 |
| HRF | 45 | 0.7285 | 0.7131–0.7436 | 0.7839 | 0.5134 |
| CHASE_DB1 | 28 | 0.6856 | 0.6578–0.7113 | 0.7332 | 0.4553 |

The FIVES and HRF intervals use image-level bootstrap resampling. CHASE_DB1
uses 14 participant-level bootstrap units because each participant contributes
two eyes.

### Preselected configuration across three seeds

The degradation-trained lightweight configuration—not an individual
checkpoint—achieved mean Dice 0.8110 on FIVES, 0.7498 on HRF and 0.7168 on
CHASE_DB1. The single attached checkpoint should not be presented as the
universal best seed.

## Limitations and failure modes

- Thin-vessel recall remains substantially below overlap metrics; a high Dice
  score can conceal missing narrow branches.
- Severe darkness, uneven illumination and low contrast can cause extensive
  false negatives or near-total failure.
- External performance is lower than within-dataset performance and varies by
  dataset and annotation policy.
- FIVES does not provide public patient identifiers sufficient to verify a
  patient-disjoint development split.
- Field-of-view estimation and human annotation disagreement introduce
  measurement uncertainty.
- CPU inference on the accepted local Docker stack took 34.56 seconds for one
  2048 × 2048 image; latency depends strongly on hardware and concurrency.

Metric-selected panels and their hashes are recorded in
`provenance/qualitative_examples/selection_manifest.json`.

## Software, model and data terms

The checkpoint and RetinaVessel AI software are licensed under the Apache
License 2.0. Original project documentation and evidence materials are
licensed under CC BY 4.0. See the root `LICENSE`,
`LICENSE-DOCUMENTATION`, and `NOTICE` files for the exact scope.

Dataset rights remain with their respective providers. No FIVES, HRF, or
CHASE_DB1 material is sublicensed by this project. The Apache licence does not
constitute clinical validation, regulatory authorization, a performance
warranty, or approval for medical use.

## Provenance

The promoted model sidecar records the training commit, frozen-split hash,
architecture, seed and training runtime. The release attaches the checkpoint
and sidecar as separate assets. Verify the checkpoint before loading it; only
load trusted PyTorch artifacts.
