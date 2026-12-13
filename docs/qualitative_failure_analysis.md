# Qualitative success and failure analysis

## Purpose and safeguards

The qualitative examples complement the aggregate test metrics; they do not
replace them and were not used to select a model or tune a threshold. Cases
were selected deterministically from all 200 images in the frozen FIVES
official test results for the preselected `lite_robust` configuration. Each
selection metric was averaged over seeds 7, 42 and 123 before ranking.

The five predefined roles were:

1. maximum across-seed mean Dice;
2. closest to the median across-seed mean Dice;
3. minimum across-seed mean Dice, retained as an extreme disagreement;
4. minimum mean Dice at or above 0.05, separating an ordinary low-performance
   example from near-zero extremes; and
5. minimum mean thin-centreline recall among images at or above median Dice.

The seed-42 deployment checkpoint renders the panels because it is the
checkpoint packaged with the application. It does not determine the case
ranking. Inference is performed at the native 2048 × 2048 resolution using
384-pixel tiles, 64-pixel overlap and the frozen 0.5 threshold. Downscaling is
only used when composing the display panels.

## Selected cases

| Role | Image | Across-seed Dice | Seed-42 Dice | Seed-42 clDice | Seed-42 thin recall |
|---|---:|---:|---:|---:|---:|
| Best overlap | `106_G` | 0.9253 | 0.9262 | 0.9297 | 0.5258 |
| Typical median | `126_G` | 0.8516 | 0.8409 | 0.8547 | 0.4472 |
| Extreme disagreement | `123_G` | 0.0051 | 0.0079 | 0.0191 | 0.0000 |
| Ordinary low performance | `113_G` | 0.2339 | 0.2650 | 0.2630 | 0.0530 |
| Thin-vessel failure despite high Dice | `44_A` | 0.8642 | 0.8127 | 0.8233 | 0.0698 |

The panels encode true-positive vessel pixels in green, false positives in red
and false negatives in blue. They are written to the ignored local directory
`outputs/qualitative_examples/`; their hashes and the source image, mask,
checkpoint and official-results hashes are recorded in
`provenance/qualitative_examples/selection_manifest.json`.

## Observations

- `106_G` retains the major vessel tree with relatively few isolated errors.
  Most visible misses occur on narrow terminal branches, consistent with thin
  recall remaining below Dice even in the best-overlap case.
- `126_G` is representative of median performance. Major vessels remain
  continuous, while multiple fine branches terminate early or disappear.
- `123_G` is a severely dark image. The reference annotation is sparse but
  non-empty, while the model predicts almost no vessel structure. The audit
  found a valid paired image and mask; therefore this is reported as extreme
  image/label/model disagreement, not asserted to be an annotation error.
- `113_G` has strong non-uniform illumination and very low visible contrast.
  The prediction is largely confined to the optic-disc region, producing
  extensive false negatives in the dim periphery.
- `44_A` illustrates the principal metric warning. Thick vessels drive a high
  Dice score, but blue error traces reveal missed thin branches, particularly
  through the bright pathological region. Its seed-42 thin-centreline recall
  is only 0.0698 despite Dice of 0.8127.

These examples support the quantitative conclusion that image quality and
thin-vessel visibility remain important failure modes. They also show why the
application must be presented as a research segmentation tool rather than a
diagnostic device.

## Reproduction

```bash
PYTHONPATH=src python -m retinavessel.qualitative \
  --data data/fives \
  --device cpu
```

CUDA may be substituted for CPU. The script rejects an unexpected checkpoint
hash or incomplete seed set before performing inference.
