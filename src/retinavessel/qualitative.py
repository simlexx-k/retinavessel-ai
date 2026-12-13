"""Auditable selection and rendering of FIVES qualitative examples.

Case selection uses the frozen, across-seed official-test results.  A single
seed-42 checkpoint is used only to render the application-style predictions;
it is not used to choose the winning model configuration.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import load_manifest, read_pair
from .inference import choose_device, predict_probability
from .metrics import approx_fov, compute_metrics
from .validation import _load_checkpoint


SELECTION_ROLES = (
    "best_overlap",
    "typical_median",
    "extreme_disagreement",
    "ordinary_low_performance",
    "thin_vessel_failure_despite_high_dice",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    """Use repository-relative paths when possible in tracked provenance."""
    path = path.resolve()
    try:
        return str(path.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def read_official_records(path: Path, configuration: str) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file)
                if row["configuration"] == configuration]
    if not rows:
        raise ValueError(f"No official-test rows for configuration {configuration!r}")
    return rows


def aggregate_cases(records: list[dict]) -> list[dict]:
    """Average selection metrics over seeds for every official-test image."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        grouped[row["image_id"]].append(row)
    cases = []
    for image_id, rows in grouped.items():
        seeds = sorted(int(row["seed"]) for row in rows)
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed rows for {image_id}")
        disease_groups = {row["disease_group"] for row in rows}
        if len(disease_groups) != 1:
            raise ValueError(f"Inconsistent disease group for {image_id}")
        cases.append({
            "image_id": image_id,
            "disease_group": disease_groups.pop(),
            "seeds": seeds,
            "mean_dice": float(np.mean([float(row["dice"]) for row in rows])),
            "mean_cldice": float(np.mean([float(row["cldice"]) for row in rows])),
            "mean_thin_centerline_recall": float(np.mean([
                float(row["thin_centerline_recall"]) for row in rows
            ])),
        })
    return sorted(cases, key=lambda case: case["image_id"])


def select_cases(cases: list[dict], extreme_dice_cutoff: float = 0.05) -> list[dict]:
    """Select complementary cases using predefined, deterministic rules.

    Near-zero Dice cases are retained as an extreme-disagreement category but
    excluded from the ordinary-failure category.  This prevents an unusual
    label/image discordance from standing in for a typical model failure.
    """
    if len(cases) < len(SELECTION_ROLES):
        raise ValueError("Too few cases for qualitative selection")
    dice_median = median(case["mean_dice"] for case in cases)
    ordinary = [case for case in cases if case["mean_dice"] >= extreme_dice_cutoff]
    high_dice = [case for case in cases if case["mean_dice"] >= dice_median]
    if not ordinary or not high_dice:
        raise ValueError("Selection strata are empty")

    chosen = {
        "best_overlap": max(cases, key=lambda case: (case["mean_dice"], case["image_id"])),
        "typical_median": min(
            cases,
            key=lambda case: (abs(case["mean_dice"] - dice_median), case["image_id"]),
        ),
        "extreme_disagreement": min(
            cases, key=lambda case: (case["mean_dice"], case["image_id"])
        ),
        "ordinary_low_performance": min(
            ordinary, key=lambda case: (case["mean_dice"], case["image_id"])
        ),
        "thin_vessel_failure_despite_high_dice": min(
            high_dice,
            key=lambda case: (
                case["mean_thin_centerline_recall"],
                case["mean_dice"],
                case["image_id"],
            ),
        ),
    }
    image_ids = [chosen[role]["image_id"] for role in SELECTION_ROLES]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError(f"Selection roles are not distinct: {image_ids}")
    return [{"role": role, **chosen[role]} for role in SELECTION_ROLES]


def _font(size: int):
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default()


def _overlay(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int], alpha=.72):
    array = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    array[mask] = array[mask] * (1 - alpha) + np.asarray(color) * alpha
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def _error_map(image: Image.Image, pred: np.ndarray, truth: np.ndarray, fov: np.ndarray):
    base = np.asarray(image.convert("RGB"), dtype=np.float32) * 0.28
    colors = np.zeros_like(base)
    tp = pred & truth & fov
    fp = pred & ~truth & fov
    fn = ~pred & truth & fov
    colors[tp] = (35, 220, 130)    # true positive: green
    colors[fp] = (255, 70, 85)     # false positive: red
    colors[fn] = (70, 145, 255)    # false negative: blue
    errors = tp | fp | fn
    base[errors] = colors[errors]
    base[~fov] *= .25
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def render_panel(
    image: Image.Image,
    truth: np.ndarray,
    probability: np.ndarray,
    fov: np.ndarray,
    threshold: float,
    title: str,
    subtitle: str,
    output: Path,
    display_size: int,
):
    pred = probability >= threshold
    panels = (
        ("Fundus image", image.convert("RGB")),
        ("Reference vessels", _overlay(image, truth & fov, (35, 220, 130))),
        ("Predicted vessels", _overlay(image, pred & fov, (245, 210, 55))),
        ("Errors: TP green · FP red · FN blue", _error_map(image, pred, truth, fov)),
    )
    header_height, label_height, gap = 112, 44, 12
    width = len(panels) * display_size + (len(panels) - 1) * gap
    canvas = Image.new("RGB", (width, header_height + label_height + display_size), "#07131a")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), title, fill="#f1f8f5", font=_font(28))
    draw.text((16, 57), subtitle, fill="#a9c5bd", font=_font(18))
    for index, (label, panel) in enumerate(panels):
        x = index * (display_size + gap)
        draw.text((x + 8, header_height + 8), label, fill="#d8e8e3", font=_font(17))
        resized = panel.resize((display_size, display_size), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x, header_height + label_height))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def generate(args) -> dict:
    official_csv = Path(args.official_csv).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    records = read_official_records(official_csv, args.configuration)
    cases = aggregate_cases(records)
    selected = select_cases(cases, args.extreme_dice_cutoff)

    expected_seeds = sorted(int(seed) for seed in args.expected_seeds)
    if any(case["seeds"] != expected_seeds for case in cases):
        raise ValueError("Official results do not contain the expected seed set per image")
    checkpoint_hash = _sha256(checkpoint_path)
    if checkpoint_hash != args.checkpoint_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: expected {args.checkpoint_sha256}, got {checkpoint_hash}"
        )

    test_samples = {sample.id: sample for sample in load_manifest(args.data, "test")}
    missing = {case["image_id"] for case in selected} - set(test_samples)
    if missing:
        raise ValueError(f"Selected test images are unavailable: {sorted(missing)}")
    seed_records = {
        row["image_id"]: row for row in records if int(row["seed"]) == args.render_seed
    }
    if {case["image_id"] for case in selected} - set(seed_records):
        raise ValueError(f"Missing seed-{args.render_seed} official records")

    device = choose_device(args.device)
    model, metadata = _load_checkpoint(checkpoint_path, device)
    if metadata["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("Loaded checkpoint hash changed unexpectedly")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_cases = []
    for case in selected:
        sample = test_samples[case["image_id"]]
        image, mask_image = read_pair(sample)
        truth = np.asarray(mask_image) > 127
        fov = approx_fov(image)
        probability = predict_probability(
            model, image, device, tile=metadata["tile"], overlap=metadata["overlap"]
        )
        metrics = compute_metrics(
            probability,
            truth,
            fov,
            threshold=metadata["threshold"],
            include_topology=True,
        )
        official = seed_records[case["image_id"]]
        panel_path = output_dir / f"{case['role']}__{case['image_id']}.png"
        title = f"{case['role'].replace('_', ' ').title()} · FIVES {case['image_id']}"
        subtitle = (
            f"Across-seed mean Dice {case['mean_dice']:.4f} · "
            f"render seed {args.render_seed}: Dice {float(official['dice']):.4f}, "
            f"clDice {float(official['cldice']):.4f}, "
            f"thin recall {float(official['thin_centerline_recall']):.4f}"
        )
        render_panel(
            image, truth, probability, fov, metadata["threshold"], title, subtitle,
            panel_path, args.display_size,
        )
        manifest_cases.append({
            **case,
            "source_image": _portable_path(sample.image),
            "source_image_sha256": _sha256(sample.image),
            "ground_truth": _portable_path(sample.mask),
            "ground_truth_sha256": _sha256(sample.mask),
            "official_render_seed_metrics": {
                name: float(official[name]) for name in (
                    "dice", "iou", "sensitivity", "specificity", "precision",
                    "cldice", "thin_centerline_recall", "skeleton_component_ratio",
                )
            },
            "locally_recomputed_render_metrics": {
                name: float(value) if isinstance(value, (float, np.floating)) else int(value)
                for name, value in metrics.items()
            },
            "panel": _portable_path(panel_path),
            "panel_sha256": _sha256(panel_path),
        })

    manifest = {
        "schema_version": 1,
        "purpose": "Reproducible qualitative success and failure analysis",
        "selection_basis": {
            "partition": "FIVES original official test partition",
            "configuration": args.configuration,
            "aggregation": "unweighted arithmetic mean over seeds per image",
            "expected_seeds": expected_seeds,
            "rules": {
                "best_overlap": "maximum across-seed mean Dice",
                "typical_median": "minimum absolute distance from median across-seed mean Dice",
                "extreme_disagreement": "minimum across-seed mean Dice",
                "ordinary_low_performance": (
                    f"minimum across-seed mean Dice at or above {args.extreme_dice_cutoff}"
                ),
                "thin_vessel_failure_despite_high_dice": (
                    "minimum across-seed mean thin-centreline recall among images at or above "
                    "the median across-seed mean Dice"
                ),
            },
            "official_results": _portable_path(official_csv),
            "official_results_sha256": _sha256(official_csv),
        },
        "rendering": {
            "checkpoint": _portable_path(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
            "render_seed": args.render_seed,
            "device": str(device),
            "architecture": metadata["architecture"],
            "tile": metadata["tile"],
            "overlap": metadata["overlap"],
            "threshold": metadata["threshold"],
            "native_resolution_inference": True,
            "display_downscale_only": args.display_size,
            "error_colors": {"true_positive": "green", "false_positive": "red", "false_negative": "blue"},
        },
        "cases": manifest_cases,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="FIVES dataset root or containing directory")
    parser.add_argument("--official-csv", default="provenance/official_test/official_test_per_image.csv")
    parser.add_argument("--checkpoint", default="models/lite_robust_seed42_candidate-b48e12f1e17c.pt")
    parser.add_argument(
        "--checkpoint-sha256",
        default="b48e12f1e17c7434f14b2adf51b2aac976b7a07b007049d7463eac34fa567395",
    )
    parser.add_argument("--configuration", default="lite_robust")
    parser.add_argument("--expected-seeds", nargs="+", type=int, default=[7, 42, 123])
    parser.add_argument("--render-seed", type=int, default=42)
    parser.add_argument("--extreme-dice-cutoff", type=float, default=.05)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--display-size", type=int, default=560)
    parser.add_argument("--output-dir", default="outputs/qualitative_examples")
    parser.add_argument("--manifest", default="provenance/qualitative_examples/selection_manifest.json")
    return parser


def main():
    args = build_parser().parse_args()
    manifest = generate(args)
    print(f"wrote {len(manifest['cases'])} qualitative panels to {args.output_dir}")
    for case in manifest["cases"]:
        print(f"  {case['role']}: {case['image_id']} (mean Dice={case['mean_dice']:.4f})")
    print(f"manifest: {args.manifest}")


if __name__ == "__main__":
    main()
