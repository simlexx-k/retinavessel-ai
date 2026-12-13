# Research provenance

This directory is the durable evidence ledger for completed RetinaVessel
experiments. It keeps executed notebooks and compact result materials in Git,
while large checkpoint archives remain external and are identified by size,
SHA-256 and expected contents in `manifest.json`.

## Layout

- `notebooks/executed/`: immutable Kaggle notebooks with cell outputs.
- `runs/<seed>/`: exact training manifests and compact validation tables
  extracted from the verified run archives.
- `official_test/`: the complete compact V6 result ledger, including 1,800
  image-level rows, summaries, environment records and internal checksums.
- `external_validation/`: the complete compact V7 HRF/CHASE_DB1 ledger,
  including 657 image-level rows, observer analysis and environment records.
- `manifest.json`: machine-readable notebook, dataset, run, checkpoint and
  external-artifact identities.
- `artifact-checksums.sha256`: conventional checksums for the external ZIPs.
- `verify.py`: verifies tracked notebooks and, optionally, downloaded ZIPs.

Notebook templates normally remain at the repository root, but Kaggle's GitHub
save operation replaced the root V5 file with the byte-exact executed download.
The manifest records that file as `original_path`; normalized archival copies
of completed V1–V5 notebooks live under `notebooks/executed/`. The deterministic
three-seed aggregation inputs, outputs and script are under `aggregation/` and
`aggregate.py`. The root V6 notebook is the frozen source template. Its executed
counterpart and the completed official-test records are now archived here.
The root V7 notebook is the repaired frozen source template. Its executed
counterpart, recovery cell and completed external-validation records are now
archived here.

## Verify

Verify the Git-tracked evidence:

```bash
python provenance/verify.py
```

Also verify the downloaded checkpoint/result archives:

```bash
python provenance/verify.py \
  --artifacts-dir /mnt/c/Users/simon/Downloads \
  --require-artifacts
```

## Adding a completed run

1. Save the completed Kaggle notebook version and download both the executed
   `.ipynb` and final artifact ZIP.
2. Run a full ZIP integrity test and calculate SHA-256 before extracting data.
3. Copy the executed notebook into `notebooks/executed/`; do not clear or edit
   its outputs.
4. Copy only compact manifests and summary tables into `runs/<seed>/`.
5. Add the notebook, archive, checkpoint hashes and protocol facts to
   `manifest.json`, then update `artifact-checksums.sha256`.
6. Run `verify.py` and the repository test suite before committing.

The official FIVES test was opened exactly once in V6 after the multi-seed
decision and analysis policy were frozen. The ledger records all nine planned
checkpoints, 200 images per checkpoint and 1,800 image-level rows. These results
must not be used to revise the frozen model, threshold or inference policy.
The same boundary applies to V7: HRF and CHASE_DB1 results measure transfer but
cannot revise the selected configuration or choose an individual training
seed.
