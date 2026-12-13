import copy
import csv
import json
from pathlib import Path

import pytest

from retinavessel.external_validation import (
    _cluster_bootstrap,
    _configuration_summaries,
    _write_csv,
    validate_external_plan,
)
from retinavessel.official_test import METRICS


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "external_validation_plan.json"
CHECKPOINT_PLAN = ROOT / "docs" / "fives_official_test_plan.json"


def test_external_plan_locks_datasets_checkpoints_and_inference():
    plan = json.loads(PLAN.read_text())
    checkpoints, datasets = validate_external_plan(plan, CHECKPOINT_PLAN)

    assert len(checkpoints) == 9
    assert list(datasets) == ["hrf", "chase_db1"]
    assert datasets["hrf"]["primary_annotation"] == "manual1"
    assert datasets["hrf"]["fov_policy"] == "published_mask"
    assert datasets["chase_db1"]["primary_annotation"] == "1stHO"
    assert datasets["chase_db1"]["secondary_annotation"] == "2ndHO"
    assert datasets["chase_db1"]["bootstrap_unit"] == "subject"


def test_external_plan_rejects_changed_threshold():
    plan = json.loads(PLAN.read_text())
    changed = copy.deepcopy(plan)
    changed["inference"]["threshold"] = 0.51

    with pytest.raises(ValueError, match="inference policy"):
        validate_external_plan(changed, CHECKPOINT_PLAN)


def test_chase_bootstrap_clusters_paired_eyes_by_subject():
    records = [
        {"subject_id": "01", "dice": 0.2},
        {"subject_id": "01", "dice": 0.4},
        {"subject_id": "02", "dice": 0.8},
        {"subject_id": "02", "dice": 1.0},
    ]

    estimate, lower, upper = _cluster_bootstrap(
        records, "dice", "subject_id", repetitions=1000, seed=2026
    )

    assert estimate == pytest.approx(0.6)
    assert lower == pytest.approx(0.3)
    assert upper == pytest.approx(0.9)


def test_configuration_summary_preserves_three_seed_structure_per_dataset():
    records = []
    for dataset in ("hrf", "chase_db1"):
        image_subjects = (
            (("01_h", "01"), ("02_h", "02"))
            if dataset == "hrf"
            else (("Image_01L", "01"), ("Image_01R", "01"),
                  ("Image_02L", "02"), ("Image_02R", "02"))
        )
        for configuration_index, configuration in enumerate(
            ("unet", "lite_unet", "lite_robust")
        ):
            for seed_index, seed in enumerate((7, 42, 123)):
                for image_index, (image_id, subject_id) in enumerate(image_subjects):
                    value = 0.5 + configuration_index * 0.1 + seed_index * 0.01
                    records.append({
                        "dataset": dataset,
                        "configuration": configuration,
                        "seed": seed,
                        "image_id": image_id,
                        "subject_id": subject_id,
                        **{metric: value + image_index * 0.001 for metric in METRICS},
                    })

    rows = _configuration_summaries(records, repetitions=20, bootstrap_seed=2026)

    assert len(rows) == 6
    chase = next(
        row for row in rows
        if row["dataset"] == "chase_db1" and row["configuration"] == "lite_robust"
    )
    assert chase["seed_count"] == 3
    assert chase["image_count_per_seed"] == 4
    assert chase["bootstrap_unit"] == "subject"
    assert chase["bootstrap_unit_count"] == 2


def test_csv_writer_uses_union_of_dataset_specific_columns(tmp_path):
    destination = tmp_path / "combined.csv"
    _write_csv(destination, [
        {"dataset": "hrf", "dice_image_bootstrap_ci95_lower": 0.7},
        {"dataset": "chase_db1", "dice_subject_bootstrap_ci95_lower": 0.6},
    ])

    with destination.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert list(rows[0]) == [
        "dataset",
        "dice_image_bootstrap_ci95_lower",
        "dice_subject_bootstrap_ci95_lower",
    ]
    assert rows[0]["dice_subject_bootstrap_ci95_lower"] == ""
    assert rows[1]["dice_image_bootstrap_ci95_lower"] == ""
