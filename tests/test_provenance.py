import csv
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "provenance"


def test_v1_0_1_declares_licensing_without_changing_model():
    previous = json.loads((PROVENANCE / "releases" / "v1.0.0.json").read_text())
    current = json.loads((PROVENANCE / "releases" / "v1.0.1.json").read_text())

    assert current["licensing"] == {
        "software_and_model": "Apache-2.0",
        "original_documentation_and_evidence": "CC-BY-4.0",
        "third_party_material_relicensed": False,
        "first_licensed_release": True,
    }
    assert current["application_model"]["sha256"] == previous["application_model"]["sha256"]
    assert current["application_model"]["bytes"] == previous["application_model"]["bytes"]
    assert current["application_model"]["changed_since_v1.0.0"] is False
    assert set(current["license_assets"]) == {
        "LICENSE",
        "LICENSE-DOCUMENTATION",
        "NOTICE",
    }
    assert set(current["planned_assets"]) == {
        "lite_robust_seed42_candidate-b48e12f1e17c.pt",
        "lite_robust_seed42_candidate-b48e12f1e17c.json",
        "retinavessel-ai-v1.0.1-evidence.zip",
        "LICENSE",
        "LICENSE-DOCUMENTATION",
        "NOTICE",
        "SHA256SUMS.txt",
    }


def test_predeclared_official_test_is_recorded_as_completed_once():
    manifest = json.loads((PROVENANCE / "manifest.json").read_text())

    assert manifest["dataset"]["official_test_evaluated"] is True
    assert all(
        item.get("official_test_evaluated") is not True
        for item in manifest["planned_notebooks"]
    )
    assert {run["seed"] for run in manifest["external_artifacts"] if "seed" in run} == {7, 42, 123}
    official_runs = [
        run for run in manifest["external_artifacts"]
        if run["official_test_evaluated"] is True
    ]
    assert len(official_runs) == 1
    assert official_runs[0]["bytes"] == 209991
    assert official_runs[0]["checkpoint_count"] == 9
    assert official_runs[0]["official_test_image_count"] == 200
    assert official_runs[0]["per_image_row_count"] == 1800
    assert official_runs[0]["run_id"] == "official-fives-test-v6"
    assert official_runs[0]["status"] == "complete"
    assert len(manifest["checkpoints"]) == 9

    seed123 = next(
        notebook
        for notebook in manifest["executed_notebooks"]
        if notebook["path"].endswith("retinavessel-ai-v5-seed123.ipynb")
    )
    assert seed123["original_path"] == "retinavessel-ai-v5-seed123.ipynb"
    assert "source_template" not in seed123

    v6 = next(
        notebook
        for notebook in manifest["executed_notebooks"]
        if notebook["path"].endswith("retinavessel-ai-v6-official-test.ipynb")
    )
    assert v6["official_test_evaluated"] is True
    assert v6["completed_record_count"] == 1800
    assert v6["extra_diagnostic_cells"] == 1


def test_external_validation_v7_is_completed_and_archived():
    manifest = json.loads((PROVENANCE / "manifest.json").read_text())

    assert manifest["planned_notebooks"] == []
    assert manifest["external_validation"]["evaluated"] is True
    assert manifest["external_validation"]["per_image_record_count"] == 657
    v7 = next(
        notebook
        for notebook in manifest["executed_notebooks"]
        if notebook["path"].endswith("retinavessel-v7-external-validation.ipynb")
    )
    assert v7["path"] == (
        "provenance/notebooks/executed/retinavessel-v7-external-validation.ipynb"
    )
    assert v7["evaluation_code_commit"] == "6694e0902b76a2c73d0bc55c39e5168e65b64e68"
    assert v7["external_validation_evaluated"] is True
    assert v7["completed_record_count"] == 657
    assert v7["error_outputs"] == 0
    assert len(manifest["executed_notebooks"]) == 7


def test_external_validation_results_match_frozen_v7_record():
    external = PROVENANCE / "external_validation"
    state = json.loads((external / "external_state.json").read_text())
    report = json.loads((external / "external_report.json").read_text())
    preflight = json.loads((external / "preflight.json").read_text())

    assert state["status"] == "complete"
    assert state["external_validation_evaluated"] is True
    assert state["completed_record_count"] == 657
    assert len(state["completed_units"]) == 18
    assert report["external_validation_evaluated"] is True
    assert report["fine_tuned"] is False
    assert report["image_counts"] == {"hrf": 45, "chase_db1": 28}
    assert report["selected_configuration_remains"] == "lite_robust"
    assert preflight["code_commit"] == "6694e0902b76a2c73d0bc55c39e5168e65b64e68"
    assert preflight["resumed_after_summary_writer_fix"] is True

    per_image = list(csv.DictReader((external / "external_per_image.csv").open()))
    assert len(per_image) == 657
    for dataset, image_count in (("hrf", 45), ("chase_db1", 28)):
        dataset_rows = [row for row in per_image if row["dataset"] == dataset]
        assert len(dataset_rows) == 9 * image_count
        assert len({row["model_id"] for row in dataset_rows}) == 9
        assert all(
            len({row["image_id"] for row in dataset_rows if row["model_id"] == model_id})
            == image_count
            for model_id in {row["model_id"] for row in dataset_rows}
        )
    chase_rows = [row for row in per_image if row["dataset"] == "chase_db1"]
    assert len({row["subject_id"] for row in chase_rows}) == 14

    rows = list(csv.DictReader(
        (external / "external_configuration_summary.csv").open()
    ))
    assert len(rows) == 6
    lookup = {(row["dataset"], row["configuration"]): row for row in rows}
    assert float(lookup[("hrf", "lite_robust")]["mean_dice_across_seeds"]) == pytest.approx(
        0.7497830403361826
    )
    assert float(lookup[("chase_db1", "unet")]["mean_dice_across_seeds"]) == pytest.approx(
        0.723284432313844
    )
    assert float(
        lookup[("chase_db1", "lite_robust")]["mean_cldice_across_seeds"]
    ) == pytest.approx(0.7553324834887745)
    assert report["chase_interobserver_summary"]["dice"][0] == pytest.approx(
        0.7768872280858282
    )


def test_frozen_multiseed_decision_matches_aggregation():
    summary = json.loads((PROVENANCE / "aggregation" / "multiseed_summary.json").read_text())

    assert summary["seeds"] == [7, 42, 123]
    assert summary["official_test_evaluated"] is False
    assert summary["decision"]["selected_configuration"] == "lite_robust"
    assert summary["decision"]["individual_seed_selected"] is False
    assert all(summary["decision"]["robust_wins_every_seed"].values())
    assert summary["decision"]["parameter_reduction_vs_unet_fraction"] == pytest.approx(
        0.8797635758315398
    )

    rows = list(csv.DictReader(
        (PROVENANCE / "aggregation" / "clean_metrics_across_seeds.csv").open()
    ))
    by_configuration = {row["configuration"]: row for row in rows}
    assert float(by_configuration["lite_robust"]["mean_dice_across_seed_mean"]) == pytest.approx(
        0.8466228599142087
    )
    assert float(by_configuration["lite_robust"]["mean_cldice_across_seed_mean"]) == pytest.approx(
        0.8571723294678723
    )
    assert float(
        by_configuration["lite_robust"]["mean_thin_centerline_recall_across_seed_mean"]
    ) == pytest.approx(0.35462186218037356)

    effects = list(csv.DictReader(
        (PROVENANCE / "aggregation" / "robust_minus_clean_across_seeds.csv").open()
    ))
    assert len(effects) == 8
    for row in effects:
        assert float(row["dice_difference_across_seed_mean"]) > 0
        assert float(row["cldice_difference_across_seed_mean"]) > 0
        assert float(row["thin_centerline_recall_difference_across_seed_mean"]) > 0


def test_official_test_results_match_frozen_v6_record():
    official = PROVENANCE / "official_test"
    state = json.loads((official / "official_test_state.json").read_text())
    assert state["status"] == "complete"
    assert state["official_test_evaluated"] is True
    assert state["completed_record_count"] == 1800
    assert len(state["completed_model_ids"]) == 9

    rows = list(csv.DictReader(
        (official / "official_test_configuration_summary.csv").open()
    ))
    assert len(rows) == 3
    by_configuration = {row["configuration"]: row for row in rows}
    assert float(by_configuration["lite_robust"]["mean_dice_across_seeds"]) == pytest.approx(
        0.8109913370277253
    )
    assert float(by_configuration["lite_robust"]["mean_cldice_across_seeds"]) == pytest.approx(
        0.8193556889484044
    )
    assert float(
        by_configuration["lite_robust"]["mean_thin_centerline_recall_across_seeds"]
    ) == pytest.approx(0.3240550696354108)
    assert float(by_configuration["lite_robust"]["dice_across_seed_sample_sd"]) < float(
        by_configuration["lite_unet"]["dice_across_seed_sample_sd"]
    )
