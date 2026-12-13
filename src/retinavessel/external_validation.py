"""Plan-locked, no-fine-tuning evaluation on HRF and CHASE_DB1."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import time

import numpy as np
import torch

from .degradations import stable_degradation_seed
from .external_data import (
    ExternalSample,
    external_content_manifest,
    load_chase_db1,
    load_hrf,
    read_external_sample,
)
from .inference import choose_device, predict_probability
from .metrics import approx_fov, compute_metrics
from .official_test import METRICS, _validate_plan as validate_checkpoint_plan
from .validation import _load_checkpoint, _synchronize, _warm_up


DATASET_IDS = ("hrf", "chase_db1")
CONFIGURATIONS = ("unet", "lite_unet", "lite_robust")
SEEDS = (7, 42, 123)


def _digest(path: Path) -> str:
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    # Some combined external tables deliberately contain dataset-specific
    # columns (for example image-bootstrap HRF intervals and subject-bootstrap
    # CHASE_DB1 intervals). Build a stable union instead of assuming that the
    # first row defines the complete schema.
    fieldnames = list(dict.fromkeys(
        field
        for row in rows
        for field in row
    ))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_records(path: Path) -> list[dict[str, object]]:
    with path.open(newline="") as stream:
        rows: list[dict[str, object]] = list(csv.DictReader(stream))
    integer_fields = {
        "seed", "parameters", "parameter_bytes", "peak_accelerator_bytes",
        "tp", "fp", "fn", "tn", "thin_centerline_pixels",
        "predicted_skeleton_components", "truth_skeleton_components",
    }
    float_fields = {"latency_ms", *METRICS, *{f"observer2_{name}" for name in METRICS}}
    for row in rows:
        for field in integer_fields:
            row[field] = int(row[field])
        for field in float_fields:
            row[field] = float(row[field]) if row[field] not in ("", None) else None
    return rows


def validate_external_plan(
    plan: dict[str, object], checkpoint_plan_path: Path
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    if plan.get("schema_version") != 1:
        raise ValueError("Unsupported external-validation plan schema")
    if plan.get("selected_configuration") != "lite_robust":
        raise ValueError("Frozen external selected configuration changed")
    if plan.get("individual_seed_selected") is not False:
        raise ValueError("External validation must not select an individual seed")
    if plan.get("evaluate_all_nine_checkpoints") is not True:
        raise ValueError("External validation must evaluate all nine checkpoints")
    if _digest(checkpoint_plan_path) != plan.get("checkpoint_plan_sha256"):
        raise ValueError("Frozen checkpoint-plan hash changed")
    checkpoint_plan = json.loads(checkpoint_plan_path.read_text())
    checkpoints = validate_checkpoint_plan(checkpoint_plan)

    expected_inference = {
        "tile": 384, "overlap": 64, "threshold": 0.5, "warmup_runs": 2,
        "resize": False, "fine_tune": False, "postprocess": False,
    }
    if plan.get("inference") != expected_inference:
        raise ValueError("Frozen external inference policy changed")
    if plan.get("uncertainty") != {"bootstrap_repetitions": 2000, "bootstrap_seed": 2026}:
        raise ValueError("Frozen external uncertainty policy changed")
    if plan.get("topology") != {
        "enabled": True,
        "thin_centerline_max_radius_pixels": 2.0,
        "prediction_tolerance_pixels": 1,
    }:
        raise ValueError("Frozen external topology policy changed")
    if plan.get("reporting") != {
        "primary_reference_only_for_model_ranking": True,
        "chase_second_observer_sensitivity_analysis": True,
        "cross_dataset_pooled_score": False,
        "official_test_or_external_results_may_change_frozen_model": False,
    }:
        raise ValueError("Frozen external reporting policy changed")

    datasets = plan.get("datasets")
    if not isinstance(datasets, list) or [item.get("id") for item in datasets] != list(DATASET_IDS):
        raise ValueError("External dataset order or membership changed")
    by_id = {str(item["id"]): item for item in datasets}
    expected = {
        "hrf": (45, None, 135, "manual1", None, "published_mask", "image"),
        "chase_db1": (28, 14, 84, "1stHO", "2ndHO", "image_derived_threshold_10", "subject"),
    }
    for dataset_id, values in expected.items():
        item = by_id[dataset_id]
        actual = (
            item.get("sample_count"), item.get("subject_count"), item.get("input_file_count"),
            item.get("primary_annotation"), item.get("secondary_annotation"),
            item.get("fov_policy"), item.get("bootstrap_unit"),
        )
        if actual != values:
            raise ValueError(f"Frozen dataset policy changed for {dataset_id}")
        digest = item.get("content_manifest_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"Invalid content-manifest hash for {dataset_id}")
    return checkpoints, by_id


def _load_and_verify_datasets(
    hrf_path: str, chase_path: str, specifications: dict[str, dict[str, object]]
) -> dict[str, list[ExternalSample]]:
    datasets = {
        "hrf": load_hrf(hrf_path),
        "chase_db1": load_chase_db1(chase_path),
    }
    for dataset_id, samples in datasets.items():
        records, digest = external_content_manifest(samples)
        expected = specifications[dataset_id]
        if len(samples) != expected["sample_count"]:
            raise ValueError(f"Sample count changed for {dataset_id}")
        if len(records) != expected["input_file_count"]:
            raise ValueError(f"Input-file count changed for {dataset_id}")
        if sum(int(item["bytes"]) for item in records) != expected["input_bytes"]:
            raise ValueError(f"Input byte count changed for {dataset_id}")
        if digest != expected["content_manifest_sha256"]:
            raise ValueError(f"Content-manifest hash mismatch for {dataset_id}")
    return datasets


def _cluster_bootstrap(
    members: list[dict[str, object]], metric: str, unit_field: str,
    repetitions: int, seed: int,
) -> tuple[float, float, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for member in members:
        grouped[str(member[unit_field])].append(float(member[metric]))
    unit_means = np.asarray([mean(grouped[key]) for key in sorted(grouped)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(unit_means), size=(repetitions, len(unit_means)))
    draws = unit_means[indices].mean(axis=1)
    lower, upper = np.quantile(draws, (0.025, 0.975))
    return float(unit_means.mean()), float(lower), float(upper)


def _checkpoint_summaries(
    records: list[dict[str, object]], repetitions: int, bootstrap_seed: int
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["dataset"]), str(record["model_id"]))].append(record)
    rows: list[dict[str, object]] = []
    for (dataset, model_id), members in sorted(grouped.items()):
        first = members[0]
        unit_field = "subject_id" if dataset == "chase_db1" else "image_id"
        row: dict[str, object] = {
            "dataset": dataset,
            "model_id": model_id,
            "configuration": first["configuration"],
            "seed": first["seed"],
            "image_count": len(members),
            "bootstrap_unit_count": len({str(item[unit_field]) for item in members}),
            "parameters": first["parameters"],
            "mean_latency_ms": float(mean(float(item["latency_ms"]) for item in members)),
            "p95_latency_ms": float(np.quantile([item["latency_ms"] for item in members], 0.95)),
            "maximum_peak_accelerator_bytes": max(
                int(item["peak_accelerator_bytes"]) for item in members
            ),
        }
        for metric in METRICS:
            metric_mean, lower, upper = _cluster_bootstrap(
                members, metric, unit_field, repetitions,
                stable_degradation_seed(
                    bootstrap_seed, f"{dataset}:{model_id}", metric
                ),
            )
            row[f"mean_{metric}"] = metric_mean
            row[f"{metric}_ci95_lower"] = lower
            row[f"{metric}_ci95_upper"] = upper
        if dataset == "chase_db1":
            for metric in METRICS:
                field = f"observer2_{metric}"
                metric_mean, lower, upper = _cluster_bootstrap(
                    members, field, unit_field, repetitions,
                    stable_degradation_seed(
                        bootstrap_seed, f"{dataset}:{model_id}", field
                    ),
                )
                row[f"mean_{field}"] = metric_mean
                row[f"{field}_ci95_lower"] = lower
                row[f"{field}_ci95_upper"] = upper
        rows.append(row)
    return rows


def _configuration_summaries(
    records: list[dict[str, object]], repetitions: int, bootstrap_seed: int
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in DATASET_IDS:
        unit_field = "subject_id" if dataset == "chase_db1" else "image_id"
        for configuration in CONFIGURATIONS:
            members = [
                record for record in records
                if record["dataset"] == dataset and record["configuration"] == configuration
            ]
            units = sorted({str(item[unit_field]) for item in members})
            row: dict[str, object] = {
                "dataset": dataset,
                "configuration": configuration,
                "seed_count": len(SEEDS),
                "image_count_per_seed": len(members) // len(SEEDS),
                "bootstrap_unit": unit_field.removesuffix("_id"),
                "bootstrap_unit_count": len(units),
            }
            for metric in METRICS:
                matrix = []
                for seed in SEEDS:
                    seed_members = [item for item in members if int(item["seed"]) == seed]
                    unit_values = {
                        unit: mean(
                            float(item[metric]) for item in seed_members
                            if str(item[unit_field]) == unit
                        )
                        for unit in units
                    }
                    matrix.append([unit_values[unit] for unit in units])
                array = np.asarray(matrix, dtype=np.float64)
                seed_means = array.mean(axis=1)
                rng = np.random.default_rng(
                    stable_degradation_seed(
                        bootstrap_seed, f"{dataset}:{configuration}", metric
                    )
                )
                indices = rng.integers(0, len(units), size=(repetitions, len(units)))
                draws = array[:, indices].mean(axis=2).mean(axis=0)
                lower, upper = np.quantile(draws, (0.025, 0.975))
                row[f"mean_{metric}_across_seeds"] = float(seed_means.mean())
                row[f"{metric}_across_seed_sample_sd"] = float(stdev(seed_means))
                row[f"{metric}_{row['bootstrap_unit']}_bootstrap_ci95_lower"] = float(lower)
                row[f"{metric}_{row['bootstrap_unit']}_bootstrap_ci95_upper"] = float(upper)
            rows.append(row)
    return rows


def _group_summaries(records: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in DATASET_IDS:
        for configuration in CONFIGURATIONS:
            subset = [
                item for item in records
                if item["dataset"] == dataset and item["configuration"] == configuration
            ]
            groups = sorted({str(item["group"]) for item in subset})
            for group in groups:
                members = [item for item in subset if item["group"] == group]
                image_ids = {str(item["image_id"]) for item in members}
                rows.append({
                    "dataset": dataset,
                    "configuration": configuration,
                    "group": group,
                    "image_count": len(image_ids),
                    **{
                        f"mean_{metric}_across_seeds": float(mean(
                            mean(float(item[metric]) for item in members if item["image_id"] == image_id)
                            for image_id in image_ids
                        ))
                        for metric in METRICS
                    },
                })
    return rows


def _interobserver_records(
    chase_samples: list[ExternalSample], topology: dict[str, object]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sample in chase_samples:
        image, primary, _, secondary = read_external_sample(sample)
        assert secondary is not None
        fov = approx_fov(image)
        metrics = compute_metrics(
            secondary.astype(np.float32), primary, fov, threshold=0.5,
            include_topology=True,
            thin_max_radius=float(topology["thin_centerline_max_radius_pixels"]),
            thin_tolerance=int(topology["prediction_tolerance_pixels"]),
        )
        rows.append({
            "dataset": "chase_db1",
            "image_id": sample.id,
            "subject_id": sample.subject_id,
            "eye": sample.eye,
            "comparison": "2ndHO_vs_1stHO",
            **metrics,
        })
    return rows


def run_external_validation(args) -> dict[str, object]:
    plan_path = Path(args.plan).resolve()
    checkpoint_plan_path = Path(args.checkpoint_plan).resolve()
    plan = json.loads(plan_path.read_text())
    checkpoints, dataset_specs = validate_external_plan(plan, checkpoint_plan_path)
    datasets = _load_and_verify_datasets(args.hrf_data, args.chase_data, dataset_specs)
    checkpoint_root = Path(args.checkpoint_root).resolve()
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    partial_path = output / "external_per_image.partial.csv"
    state_path = output / "external_state.json"
    if (output / "external_report.json").exists():
        raise FileExistsError("Output already contains a completed external-validation run")
    if (partial_path.exists() or state_path.exists()) and not args.resume:
        raise FileExistsError("Partial external results exist; use --resume with the same plan")
    if args.resume and partial_path.exists() != state_path.exists():
        raise ValueError("Resume requires both the partial table and state file")

    plan_sha256 = _digest(plan_path)
    records = _read_records(partial_path) if args.resume and partial_path.exists() else []
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("status") != "partial" or state.get("plan_sha256") != plan_sha256:
            raise ValueError("Partial external state does not match the frozen plan")
    expected_ids = {
        dataset: {sample.id for sample in samples}
        for dataset, samples in datasets.items()
    }
    completed: set[tuple[str, str]] = set()
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["dataset"]), str(record["model_id"]))].append(record)
    for key, members in grouped.items():
        dataset, _ = key
        if len(members) != len(expected_ids[dataset]) or {
            str(item["image_id"]) for item in members
        } != expected_ids[dataset]:
            raise ValueError(f"Partial result unit is incomplete: {key}")
        completed.add(key)

    device = choose_device(args.device)
    inference = plan["inference"]
    preflight = []
    for specification in checkpoints:
        model_id = str(specification["model_id"])
        checkpoint_path = (checkpoint_root / str(specification["relative_path"])).resolve()
        try:
            checkpoint_path.relative_to(checkpoint_root)
        except ValueError as error:
            raise ValueError(f"Checkpoint path escapes root: {checkpoint_path}") from error
        if _digest(checkpoint_path) != specification["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {model_id}")
        model, metadata = _load_checkpoint(checkpoint_path, device)
        if (
            metadata["architecture"] != specification["architecture"]
            or metadata["parameters"] != specification["parameters"]
            or metadata["training_seed"] != specification["seed"]
        ):
            raise ValueError(f"Checkpoint metadata mismatch: {model_id}")
        for field in ("tile", "overlap", "threshold"):
            if metadata[field] != inference[field]:
                raise ValueError(f"Checkpoint {field} mismatch: {model_id}")
        metadata.update({
            "model_id": model_id,
            "configuration": specification["configuration"],
            "seed": specification["seed"],
        })
        preflight.append((specification, checkpoint_path, metadata))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    topology = plan["topology"]
    for specification, checkpoint_path, metadata in preflight:
        model_id = str(specification["model_id"])
        model, loaded = _load_checkpoint(checkpoint_path, device)
        if loaded["checkpoint_sha256"] != metadata["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after preflight: {model_id}")
        for dataset_id in DATASET_IDS:
            samples = datasets[dataset_id]
            if (dataset_id, model_id) in completed:
                print(f"dataset={dataset_id}, model={model_id}: complete; skipped")
                continue
            first_image, _, _, _ = read_external_sample(samples[0])
            _warm_up(
                model, first_image, device, int(inference["tile"]),
                int(inference["overlap"]), int(inference["warmup_runs"]),
            )
            print(f"dataset={dataset_id}, model={model_id}, images={len(samples)}")
            unit_records = []
            for index, sample in enumerate(samples, 1):
                image, primary, published_fov, secondary = read_external_sample(sample)
                fov = published_fov if published_fov is not None else approx_fov(image)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _synchronize(device)
                started = time.perf_counter()
                probability = predict_probability(
                    model, image, device, tile=int(metadata["tile"]),
                    overlap=int(metadata["overlap"]),
                )
                _synchronize(device)
                latency_ms = (time.perf_counter() - started) * 1000.0
                peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                metrics = compute_metrics(
                    probability, primary, fov, threshold=float(metadata["threshold"]),
                    include_topology=True,
                    thin_max_radius=float(topology["thin_centerline_max_radius_pixels"]),
                    thin_tolerance=int(topology["prediction_tolerance_pixels"]),
                )
                observer2 = None
                if secondary is not None:
                    observer2 = compute_metrics(
                        probability, secondary, fov, threshold=float(metadata["threshold"]),
                        include_topology=True,
                        thin_max_radius=float(topology["thin_centerline_max_radius_pixels"]),
                        thin_tolerance=int(topology["prediction_tolerance_pixels"]),
                    )
                unit_records.append({
                    "dataset": dataset_id,
                    "model_id": model_id,
                    "configuration": specification["configuration"],
                    "seed": specification["seed"],
                    "architecture": metadata["architecture"],
                    "parameters": metadata["parameters"],
                    "parameter_bytes": metadata["parameter_bytes"],
                    "checkpoint_sha256": metadata["checkpoint_sha256"],
                    "image_id": sample.id,
                    "group": sample.group,
                    "subject_id": sample.subject_id,
                    "eye": sample.eye or "",
                    "fov_policy": dataset_specs[dataset_id]["fov_policy"],
                    "latency_ms": latency_ms,
                    "peak_accelerator_bytes": peak,
                    **metrics,
                    **{
                        f"observer2_{metric}": observer2[metric] if observer2 is not None else ""
                        for metric in METRICS
                    },
                })
                if index % 5 == 0 or index == len(samples):
                    print(f"  processed {index}/{len(samples)}")
            records.extend(unit_records)
            _write_csv(partial_path, records)
            completed.add((dataset_id, model_id))
            state_path.write_text(json.dumps({
                "schema_version": 1,
                "status": "partial",
                "external_validation_evaluated": True,
                "plan_sha256": plan_sha256,
                "completed_units": [f"{dataset}:{model}" for dataset, model in sorted(completed)],
                "completed_record_count": len(records),
            }, indent=2) + "\n")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    expected_count = len(checkpoints) * sum(len(samples) for samples in datasets.values())
    if len(records) != expected_count:
        raise ValueError(f"Expected {expected_count} records, found {len(records)}")
    repetitions = int(plan["uncertainty"]["bootstrap_repetitions"])
    bootstrap_seed = int(plan["uncertainty"]["bootstrap_seed"])
    checkpoint_summary = _checkpoint_summaries(records, repetitions, bootstrap_seed)
    configuration_summary = _configuration_summaries(records, repetitions, bootstrap_seed)
    group_summary = _group_summaries(records)
    interobserver = _interobserver_records(datasets["chase_db1"], topology)
    _write_csv(output / "external_per_image.csv", records)
    _write_csv(output / "external_checkpoint_summary.csv", checkpoint_summary)
    _write_csv(output / "external_configuration_summary.csv", configuration_summary)
    _write_csv(output / "external_group_summary.csv", group_summary)
    _write_csv(output / "chase_interobserver_per_image.csv", interobserver)
    interobserver_summary = {
        metric: _cluster_bootstrap(
            interobserver, metric, "subject_id", repetitions,
            stable_degradation_seed(bootstrap_seed, "chase_interobserver", metric),
        )
        for metric in METRICS
    }
    report: dict[str, object] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_validation_evaluated": True,
        "fine_tuned": False,
        "plan_sha256": plan_sha256,
        "checkpoint_plan_sha256": plan["checkpoint_plan_sha256"],
        "device": str(device),
        "pytorch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "image_counts": {key: len(value) for key, value in datasets.items()},
        "per_image_record_count": len(records),
        "configuration_summary": configuration_summary,
        "chase_interobserver_summary": interobserver_summary,
        "selected_configuration_remains": plan["selected_configuration"],
        "individual_seed_selected": False,
        "caveats": [
            "HRF uses published field-of-view masks; CHASE_DB1 uses an image-derived FOV.",
            "CHASE_DB1 confidence intervals resample 14 subjects and keep paired eyes together.",
            "HRF public files do not provide a participant grouping key, so HRF intervals resample images.",
            "External results cannot revise the frozen model, threshold, preprocessing or inference policy.",
            "This is research-only vessel segmentation, not clinical or diagnostic validation.",
        ],
    }
    (output / "external_report.json").write_text(json.dumps(report, indent=2) + "\n")
    state_path.write_text(json.dumps({
        "schema_version": 1,
        "status": "complete",
        "external_validation_evaluated": True,
        "plan_sha256": plan_sha256,
        "completed_units": [f"{dataset}:{model}" for dataset, model in sorted(completed)],
        "completed_record_count": len(records),
    }, indent=2) + "\n")
    partial_path.unlink()
    print(json.dumps({
        "output": str(output),
        "models": len(checkpoints),
        "datasets": list(DATASET_IDS),
        "per_image_records": len(records),
        "external_validation_evaluated": True,
    }, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrf-data", required=True)
    parser.add_argument("--chase-data", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--checkpoint-plan", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--out", default="outputs/external_validation_v7")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    run_external_validation(parser.parse_args())


if __name__ == "__main__":
    main()
