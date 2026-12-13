# HRF and CHASE_DB1 external-validation results

Status: **completed under the frozen V7 protocol on 13 December 2026 UTC and
independently verified on 14 December 2026**.

All nine FIVES-trained checkpoints were evaluated at native resolution on 45
HRF and 28 CHASE_DB1 images without resizing, fine-tuning, threshold changes or
postprocessing. The run produced 657 image-level model records. HRF metrics use
the published field-of-view masks and bootstrap 45 images. CHASE_DB1 metrics
use the first observer as the primary reference, an image-derived field of
view, and bootstrap 14 children while keeping paired eyes together.

## Across-seed results

| Dataset | Configuration | Dice, mean ± seed SD | 95% cluster-bootstrap CI | clDice | Sensitivity | Thin-centreline recall |
|---|---|---:|---:|---:|---:|---:|
| HRF | Standard U-Net | 0.7380 ± 0.0089 | 0.7223–0.7540 | 0.7842 | 0.8604 | 0.4200 |
| HRF | Clean lightweight U-Net | 0.7437 ± 0.0179 | 0.7270–0.7599 | **0.7982** | **0.8795** | **0.5011** |
| HRF | Robust lightweight U-Net | **0.7498 ± 0.0192** | **0.7354–0.7651** | 0.7947 | 0.8744 | 0.4857 |
| CHASE_DB1 | Standard U-Net | **0.7233 ± 0.0153** | **0.7095–0.7373** | 0.7311 | 0.7676 | 0.3338 |
| CHASE_DB1 | Clean lightweight U-Net | 0.7113 ± 0.0213 | 0.6944–0.7266 | 0.7500 | 0.8234 | 0.4197 |
| CHASE_DB1 | Robust lightweight U-Net | 0.7168 ± 0.0270 | 0.6995–0.7337 | **0.7553** | **0.8329** | **0.4308** |

The frozen robust configuration improved Dice over the clean lightweight model
by 0.0061 on HRF and 0.0054 on CHASE_DB1. It exceeded standard U-Net Dice by
0.0118 on HRF but was 0.0065 lower on CHASE_DB1. On CHASE_DB1 it nevertheless
had the highest clDice, vessel sensitivity and thin-centreline recall. The
external evidence therefore supports the robust model's topology and
sensitivity benefits but does not support a claim that it wins every dataset
or every metric.

## Domain shift relative to FIVES

Compared with official FIVES Dice, external Dice decreased for every
configuration. The drops on HRF were 0.0297 for standard U-Net, 0.0391 for the
clean lightweight model and 0.0612 for the robust lightweight model. The drops
on CHASE_DB1 were 0.0444, 0.0715 and 0.0942 respectively. These comparisons are
descriptive rather than direct benchmark rankings because dataset populations,
annotations, resolutions and field-of-view policies differ.

The result demonstrates the central external-generalisation limitation: the
degradation-trained configuration retained a small advantage over its matched
clean lightweight counterpart, but its larger within-FIVES advantage did not
transfer at the same magnitude.

## HRF group findings

For the robust lightweight configuration, mean Dice was 0.8161 on healthy
images, 0.7276 on glaucoma images and 0.7056 on diabetic-retinopathy images.
The same ordering occurred for the other configurations. Each group contains
15 images, and public participant identifiers were unavailable, so these are
descriptive image-level subgroup results.

## CHASE_DB1 observer sensitivity analysis

Agreement between the two human observers, treating the second observer as
the prediction and the first as the reference, was Dice 0.7769 (95% paired-
subject bootstrap CI 0.7663–0.7878) and clDice 0.8351 (0.8202–0.8467). Against
the second observer, model Dice was 0.6942 for standard U-Net, 0.6858 for the
clean lightweight model and 0.6928 for the robust lightweight model. The
observer-dependent shift reinforces that CHASE_DB1 results must identify the
chosen reference rather than be treated as annotation-independent scores.

## Efficiency

The lightweight architecture retains 236,156 parameters versus 1,964,097 for
standard U-Net, an 87.98% reduction. On the V7 Tesla T4, mean latency across
seeds was 756.8 ms for the robust lightweight model versus 849.9 ms for
standard U-Net on HRF (10.95% lower), and 90.7 ms versus 102.8 ms on CHASE_DB1
(11.79% lower). Peak allocated GPU memory was higher for the lightweight
architecture (93.8 MiB versus 81.9 MiB), so no memory-efficiency advantage is
claimed.

## Interpretation boundary

- The model decision was frozen before V7; external results did not select a
  configuration or individual seed.
- HRF uncertainty resamples images because participant identifiers are not
  published with the files used here.
- CHASE_DB1 uncertainty resamples children and retains both eyes together.
- Different FOV and annotation policies prevent a pooled HRF-plus-CHASE score.
- The evaluation measures research segmentation transfer, not diagnosis,
  clinical effectiveness or deployment safety.

Machine-readable evidence is under `provenance/external_validation/`; the exact
executed notebook is under `provenance/notebooks/executed/`.
