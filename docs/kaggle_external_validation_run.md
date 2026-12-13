# Kaggle V7 external-validation run

V7 evaluates the nine frozen FIVES-trained checkpoints on HRF and CHASE_DB1.
It performs no training, resizing, tuning, fine-tuning, threshold selection or
postprocessing. The selected configuration remains `lite_robust` regardless
of the external result.

## Prepare the private Kaggle inputs

Reuse the private input that contains these three unmodified run archives:

- `retinavessel_v2_seed42.zip`
- `retinavessel_v4_seed7.zip`
- `retinavessel_v5_seed123.zip`

Create a second **private** Kaggle dataset containing:

- HRF `all.zip`, downloaded from the source recorded in
  `docs/external_validation_plan.json`;
- CHASE_DB1 `CHASEDB1.zip`. The Kingston dataset record is the authoritative
  source. If its archive endpoint is unavailable, the frozen plan records the
  public reference mirror used to prepare the local copy; V7 accepts it only
  when all 84 canonical image/mask files match the predeclared content hash.

Keep the original filenames. If Kaggle expands either archive while creating
the dataset, V7 can discover the extracted files instead. The notebook still
verifies the canonical hash, number and total bytes of all images and masks.
It additionally verifies the exact HRF archive when that ZIP remains attached.
Do not publish either private Kaggle dataset or include checkpoint binaries in
Git.

The `CHASEDB1.zip` currently prepared in Windows Downloads is the documented
mirror copy (SHA-256
`bb750b73633492d700e56d91578ee3cdb7e4dbd08279e7465583e9efd26790b6`),
because automated retrieval from Kingston was blocked. This transport detail
does not replace Kingston attribution and is preserved in the run provenance.

## Run

1. Import `retinavessel-ai-v7-external-validation.ipynb` into Kaggle.
2. Attach the private checkpoint-archive dataset.
3. Attach the private HRF/CHASE_DB1 dataset.
4. Enable a GPU and Internet access.
5. Choose **Run all** without editing the frozen plan or notebook cells.

The notebook pins code commit
`6694e0902b76a2c73d0bc55c39e5168e65b64e68`. It verifies all nine
checkpoints, both dataset manifests and the project test suite before
inference. The runner saves only complete dataset/checkpoint units, so the
evaluation cell can resume within the same unchanged Kaggle session.

### Recovery from the original V7 summary-writer failure

The first V7 execution completed all 657 inferences but stopped while writing
the mixed HRF/CHASE summary table. The partial table and state are valid. In
that still-open Kaggle session, run the following new code cell once, then
rerun only the original evaluation cell and every cell below it:

```python
FIXED_COMMIT = "6694e0902b76a2c73d0bc55c39e5168e65b64e68"
subprocess.run(["git", "-C", str(REPO), "fetch", "origin", "main"], check=True)
subprocess.run(["git", "-C", str(REPO), "checkout", "--detach", FIXED_COMMIT], check=True)
actual_commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
).strip()
assert actual_commit == FIXED_COMMIT
preflight["code_commit"] = actual_commit
preflight["resumed_after_summary_writer_fix"] = True
(RUN_ROOT / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
print("Repair loaded; rerun the evaluation cell now:", actual_commit)
```

The evaluation cell detects `external_state.json`, adds `--resume`, loads all
657 saved records and skips every completed dataset/checkpoint unit. It then
regenerates the summaries and report; it does not repeat model inference.

Expect 657 full-image inferences: 9 checkpoints × (45 HRF + 28 CHASE_DB1).
HRF's 3504×2336 images dominate runtime. Keep the session open until the final
archive is created.

## Download before closing the session

Download both:

- the saved, fully executed V7 notebook;
- `/kaggle/working/retinavessel_v7_external_validation.zip`.

The archive contains 657 per-image model records, per-checkpoint and
across-seed summaries for both datasets, HRF group summaries, CHASE_DB1
first-versus-second-observer analysis, environment records and a checksum
manifest. Do not write thesis conclusions from the displayed tables alone;
first ingest and independently verify both downloads into `provenance/`.
