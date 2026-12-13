# Frozen external-validation protocol

Status: **frozen before evaluation on 14 December 2026 and subsequently
completed without changing the policy.** The machine-readable source of truth is
[`external_validation_plan.json`](external_validation_plan.json).

## Purpose

This stage measures how the already frozen FIVES-trained configurations
transfer to HRF and CHASE_DB1 without adaptation. It is external validation of
retinal-vessel segmentation, not clinical or diagnostic validation. External
results cannot be used to change the selected `lite_robust` configuration,
choose one training seed, tune a threshold, alter preprocessing or add
postprocessing.

All nine checkpoints are evaluated: standard U-Net, Lite U-Net and
degradation-trained Lite U-Net for seeds 7, 42 and 123. Inference remains
native-resolution overlapping tiling (`tile=384`, `overlap=64`) with a fixed
0.5 threshold. Images are not resized and models are not fine-tuned.

## Dataset policies

### HRF

- Use all 45 images: 15 healthy, 15 diabetic-retinopathy and 15 glaucoma.
- Use `manual1` as the reference vessel mask.
- Restrict metrics to the published field-of-view mask.
- Report group-stratified results as descriptive secondary analyses.
- Because the public files do not expose a participant grouping key, bootstrap
  images and state this limitation.

The frozen HRF content manifest covers 135 files and 111,301,836 bytes. Its
canonical SHA-256 is
`b8e67e29b8d62a6855d44483ceacd43d8d9337faae96b625977c81020eab55ac`.
The source archive SHA-256 is
`a914d02cda161b7f33f25d0397c276d50e9a6cbc705e9b364a54f0adafed57e4`.

### CHASE_DB1

- Use all 28 images from 14 children, retaining both left and right eyes.
- Use the first observer (`1stHO`) as the primary reference.
- Use the second observer (`2ndHO`) only as a declared sensitivity analysis
  and report inter-observer agreement.
- Derive the field of view from the image with the frozen intensity-threshold
  method because the release does not include dedicated FOV masks.
- Bootstrap 14 subjects, keeping each child's two eyes in the same resampled
  unit.

The frozen CHASE_DB1 content manifest covers 84 files and 2,626,768 bytes. Its
canonical SHA-256 is
`9a9d2bd19fab4171457c57ea20f1a6a86f80b816362102ba26da6a2084add3f3`.
The content was independently checked against the Kingston dataset record and
the archive identity recorded in the machine-readable plan.

## Outcomes and uncertainty

For each checkpoint and dataset, report Dice, IoU, sensitivity, specificity,
precision, clDice, thin-centerline recall, skeleton-component ratio, latency
and peak accelerator allocation. Summarise configurations across the three
predeclared seeds. Use 2,000 deterministic cluster-bootstrap repetitions with
seed 2026. Do not create a pooled HRF-plus-CHASE score because their annotation
and FOV policies differ.

The runner refuses changed checkpoint hashes, dataset manifests, inference
settings, seed membership or incomplete dataset structures. It writes partial
results only after completing a whole dataset/checkpoint unit, allowing a
failed Kaggle session to resume without accepting an incomplete unit.

## Execution record

Kaggle V7 attached the three verified checkpoint archives plus both external
datasets, verified every frozen identity, ran the repository tests, then
executed:

```bash
PYTHONPATH=src python -m retinavessel.external_validation \
  --hrf-data PATH/TO/HRF \
  --chase-data PATH/TO/CHASEDB1 \
  --plan docs/external_validation_plan.json \
  --checkpoint-plan docs/fives_official_test_plan.json \
  --checkpoint-root PATH/TO/FROZEN_CHECKPOINTS \
  --device cuda --out outputs/external_validation_v7
```

The executed notebook, environment, 657 per-image records and archive
checksums were downloaded and independently verified into `provenance/`. The
results are reported separately in `external_validation_results.md` so this
document remains the pre-result protocol record.
