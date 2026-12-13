"""Generate publication-ready thesis figures from verified provenance tables."""

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/retinavessel-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "provenance" / "official_test" / "official_test_configuration_summary.csv"
EXTERNAL = ROOT / "provenance" / "external_validation" / "external_configuration_summary.csv"
OUTPUT = ROOT / "documents" / "coursework" / "drafts" / "figures"

CONFIGURATIONS = ("unet", "lite_unet", "lite_robust")
LABELS = ("Standard U-Net", "Clean Lite U-Net", "Robust Lite U-Net")
COLORS = ("#4C78A8", "#F58518", "#54A24B")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    })


def _cross_dataset_dice(official, external, destination: Path) -> None:
    official_lookup = {row["configuration"]: row for row in official}
    external_lookup = {
        (row["dataset"], row["configuration"]): row
        for row in external
    }
    dataset_ids = ("fives", "hrf", "chase_db1")
    dataset_labels = ("FIVES official test", "HRF", "CHASE_DB1")
    x = np.arange(len(dataset_ids), dtype=float)
    width = 0.24
    figure, axis = plt.subplots(figsize=(7.2, 4.1), constrained_layout=True)

    for index, (configuration, label, color) in enumerate(
        zip(CONFIGURATIONS, LABELS, COLORS)
    ):
        means = []
        lower = []
        upper = []
        for dataset in dataset_ids:
            if dataset == "fives":
                row = official_lookup[configuration]
                prefix = "dice_image_bootstrap_ci95"
            else:
                row = external_lookup[(dataset, configuration)]
                unit = "subject" if dataset == "chase_db1" else "image"
                prefix = f"dice_{unit}_bootstrap_ci95"
            value = float(row["mean_dice_across_seeds"])
            means.append(value)
            lower.append(value - float(row[f"{prefix}_lower"]))
            upper.append(float(row[f"{prefix}_upper"]) - value)
        positions = x + (index - 1) * width
        bars = axis.bar(
            positions, means, width, label=label, color=color, edgecolor="none",
            yerr=np.asarray([lower, upper]), capsize=3,
            error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": "#333333"},
        )
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in means], padding=3, fontsize=7)

    axis.set_title("Across-seed Dice under frozen inference")
    axis.set_ylabel("Mean Dice (95% cluster-bootstrap CI)")
    axis.set_xticks(x, dataset_labels)
    axis.set_ylim(0, 0.9)
    axis.set_yticks(np.arange(0, 0.91, 0.1))
    figure.legend(loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(destination, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _external_topology(external, destination: Path) -> None:
    lookup = {
        (row["dataset"], row["configuration"]): row
        for row in external
    }
    datasets = ("hrf", "chase_db1")
    labels = ("HRF", "CHASE_DB1")
    x = np.arange(len(datasets), dtype=float)
    width = 0.24
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
    metrics = (
        ("mean_cldice_across_seeds", "clDice", (0, 0.9)),
        ("mean_thin_centerline_recall_across_seeds", "Thin-centreline recall", (0, 0.6)),
    )
    for axis, (metric, title, limits) in zip(axes, metrics):
        for index, (configuration, label, color) in enumerate(
            zip(CONFIGURATIONS, LABELS, COLORS)
        ):
            values = [float(lookup[(dataset, configuration)][metric]) for dataset in datasets]
            bars = axis.bar(
                x + (index - 1) * width, values, width,
                label=label, color=color, edgecolor="none",
            )
            axis.bar_label(
                bars, labels=[f"{value:.3f}" for value in values],
                padding=2, fontsize=7, rotation=90,
            )
        axis.set_title(title)
        axis.set_xticks(x, labels)
        axis.set_ylim(*limits)
        axis.set_ylabel("Mean across three seeds")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, legend_labels, loc="outside lower center", ncols=3,
        frameon=False, fontsize=7,
    )
    figure.suptitle("External topology and thin-vessel transfer", fontsize=11)
    figure.savefig(destination, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def generate_figures() -> dict[str, Path]:
    """Create and return the two thesis figure paths."""
    official = _read(OFFICIAL)
    external = _read(EXTERNAL)
    if len(official) != 3 or len(external) != 6:
        raise ValueError("Unexpected provenance summary dimensions")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _style()
    paths = {
        "cross_dataset_dice": OUTPUT / "cross-dataset-dice.png",
        "external_topology": OUTPUT / "external-topology-thin-vessels.png",
    }
    _cross_dataset_dice(official, external, paths["cross_dataset_dice"])
    _external_topology(external, paths["external_topology"])
    return paths


if __name__ == "__main__":
    for name, path in generate_figures().items():
        print(f"generated {name}: {path.relative_to(ROOT)}")
