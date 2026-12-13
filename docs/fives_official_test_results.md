# FIVES official-test results

Status: **completed once under the frozen V6 plan on 13 December 2026 UTC**.

The official 200-image FIVES test partition was evaluated after the
configuration, checkpoints, threshold, tiled-inference settings and analysis
policy were frozen. Nine checkpoints (three configurations × seeds 7, 42 and
123) produced 1,800 image-level records. The executed notebook contains no
error outputs, and the downloaded archive and all internal result files pass
their SHA-256 checks.

## Across-seed configuration results

| Configuration | Dice, mean ± seed SD | 95% image-bootstrap CI | clDice, mean ± seed SD | Thin-centreline recall, mean ± seed SD |
|---|---:|---:|---:|---:|
| Standard U-Net | 0.7677 ± 0.0177 | 0.7439–0.7897 | 0.7733 ± 0.0220 | 0.1950 ± 0.0294 |
| Clean lightweight U-Net | 0.7828 ± 0.0149 | 0.7599–0.8042 | 0.7917 ± 0.0162 | 0.2518 ± 0.0484 |
| Robust lightweight U-Net | **0.8110 ± 0.0039** | **0.7899–0.8304** | **0.8194 ± 0.0057** | **0.3241 ± 0.0014** |

The frozen robust lightweight configuration exceeded the standard U-Net by
0.0433 Dice, 0.0461 clDice and 0.1290 thin-centreline recall. It exceeded the
clean lightweight model by 0.0282 Dice, 0.0276 clDice and 0.0723
thin-centreline recall. It also had the lowest across-seed Dice variability.
The result confirms the frozen development-stage configuration decision; no
individual seed was selected from official-test performance.

## Efficiency

The lightweight architecture contains 236,156 parameters, 87.98% fewer than
the standard U-Net's 1,964,097. On the V6 Tesla T4 environment, mean
native-resolution latency averaged 456.1 ms for the robust lightweight model
and 855.3 ms for the standard U-Net, a 46.68% reduction. Peak allocated GPU
memory was 97,457,664 bytes for the lightweight architecture versus 85,031,936
bytes for the standard U-Net; therefore, no GPU-memory reduction is claimed.

## Disease-group findings

Across the three robust lightweight seeds, mean Dice was 0.8539 for group A,
0.8159 for group D, 0.7262 for group G and 0.8479 for group N. Group G was the
most difficult subgroup for every configuration. The subgroup analysis is
descriptive because each disease group contains 50 official-test images and
public participant identifiers are unavailable.

## Interpretation boundary

- Confidence intervals resample images rather than participants.
- The retinal field of view is estimated from each clean image.
- Official-test results cannot revise the frozen model or inference policy.
- The experiment evaluates research vessel segmentation, not diagnosis or
  clinical effectiveness.
- HRF and CHASE_DB1 external, no-fine-tuning validation is now complete; see
  `docs/external_validation_results.md`.

Machine-readable evidence is under `provenance/official_test/`; the exact
executed notebook is under `provenance/notebooks/executed/`.
