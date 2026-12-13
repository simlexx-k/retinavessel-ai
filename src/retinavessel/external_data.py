"""Strict HRF and CHASE_DB1 loaders for frozen external validation."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class ExternalSample:
    dataset: str
    image: Path
    primary_mask: Path
    fov_mask: Path | None
    secondary_mask: Path | None
    group: str
    subject_id: str
    eye: str | None = None

    @property
    def id(self) -> str:
        return self.image.stem


def _find_child(parent: Path, name: str) -> Path | None:
    if not parent.is_dir():
        return None
    matches = [
        child for child in parent.iterdir()
        if child.is_dir() and child.name.casefold() == name.casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def _resolve_hrf_root(path: Path) -> Path:
    path = path.expanduser().resolve()

    def valid(candidate: Path) -> bool:
        return all(_find_child(candidate, name) is not None for name in ("images", "manual1", "mask"))

    if valid(path):
        return path
    roots = sorted({
        candidate.parent
        for candidate in path.rglob("images")
        if candidate.is_dir() and valid(candidate.parent)
    })
    if len(roots) != 1:
        raise FileNotFoundError(f"Expected one HRF images/manual1/mask root under {path}; found {roots}")
    return roots[0]


def load_hrf(path: str | Path) -> list[ExternalSample]:
    """Load the official 45-image HRF segmentation dataset."""
    root = _resolve_hrf_root(Path(path))
    image_dir = _find_child(root, "images")
    manual_dir = _find_child(root, "manual1")
    fov_dir = _find_child(root, "mask")
    assert image_dir is not None and manual_dir is not None and fov_dir is not None

    masks = {item.stem.casefold(): item for item in manual_dir.iterdir() if item.is_file()}
    fovs = {
        item.stem.casefold().removesuffix("_mask"): item
        for item in fov_dir.iterdir()
        if item.is_file()
    }
    group_map = {"h": "healthy", "dr": "diabetic_retinopathy", "g": "glaucoma"}
    samples: list[ExternalSample] = []
    for image in sorted(item for item in image_dir.iterdir() if item.suffix.casefold() in IMAGE_SUFFIXES):
        key = image.stem.casefold()
        match = re.fullmatch(r"(\d{2})_(h|dr|g)", key)
        if match is None:
            raise ValueError(f"Unexpected HRF image name: {image.name}")
        primary = masks.get(key)
        fov = fovs.get(key)
        if primary is None or fov is None:
            raise ValueError(f"Missing HRF annotation or FOV mask for {image.name}")
        number, suffix = match.groups()
        samples.append(ExternalSample(
            dataset="hrf",
            image=image,
            primary_mask=primary,
            fov_mask=fov,
            secondary_mask=None,
            group=group_map[suffix],
            subject_id=f"{suffix}-{number}",
        ))
    counts = {group: sum(sample.group == group for sample in samples) for group in group_map.values()}
    if len(samples) != 45 or set(counts.values()) != {15}:
        raise ValueError(f"Expected HRF 45 images with 15 per group; found {len(samples)}, {counts}")
    return samples


def _resolve_chase_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    candidates = {item.parent for item in path.rglob("Image_01L.jpg")}
    if (path / "Image_01L.jpg").is_file():
        candidates.add(path)
    valid = sorted(
        candidate for candidate in candidates
        if (candidate / "Image_01L_1stHO.png").is_file()
        and (candidate / "Image_01L_2ndHO.png").is_file()
    )
    if len(valid) != 1:
        raise FileNotFoundError(f"Expected one flat CHASE_DB1 root under {path}; found {valid}")
    return valid[0]


def load_chase_db1(path: str | Path) -> list[ExternalSample]:
    """Load all 28 CHASE_DB1 images and both human-observer masks."""
    root = _resolve_chase_root(Path(path))
    files = {item.name.casefold(): item for item in root.iterdir() if item.is_file()}
    samples: list[ExternalSample] = []
    for image in sorted(root.glob("Image_*.jpg")):
        match = re.fullmatch(r"Image_(\d{2})([LR])", image.stem, flags=re.IGNORECASE)
        if match is None:
            raise ValueError(f"Unexpected CHASE_DB1 image name: {image.name}")
        subject, eye = match.groups()
        primary = files.get(f"{image.stem}_1stho.png".casefold())
        secondary = files.get(f"{image.stem}_2ndho.png".casefold())
        if primary is None or secondary is None:
            raise ValueError(f"Missing CHASE_DB1 observer mask for {image.name}")
        samples.append(ExternalSample(
            dataset="chase_db1",
            image=image,
            primary_mask=primary,
            fov_mask=None,
            secondary_mask=secondary,
            group="children",
            subject_id=subject,
            eye=eye.upper(),
        ))
    subjects = {sample.subject_id for sample in samples}
    subject_counts = {subject: sum(sample.subject_id == subject for sample in samples) for subject in subjects}
    if len(samples) != 28 or len(subjects) != 14 or set(subject_counts.values()) != {2}:
        raise ValueError(
            "Expected CHASE_DB1 28 images from 14 two-eye subjects; "
            f"found {len(samples)} images and subject counts {subject_counts}"
        )
    return samples


def read_external_sample(
    sample: ExternalSample,
) -> tuple[Image.Image, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Read one image and its primary, optional FOV and secondary masks."""
    with Image.open(sample.image) as stream:
        image = stream.convert("RGB").copy()
    with Image.open(sample.primary_mask) as stream:
        primary = np.asarray(stream.convert("L")) > 127
    fov = None
    if sample.fov_mask is not None:
        with Image.open(sample.fov_mask) as stream:
            fov = np.asarray(stream.convert("L")) > 127
    secondary = None
    if sample.secondary_mask is not None:
        with Image.open(sample.secondary_mask) as stream:
            secondary = np.asarray(stream.convert("L")) > 127
    expected = (image.height, image.width)
    for role, value in (("primary", primary), ("FOV", fov), ("secondary", secondary)):
        if value is not None and value.shape != expected:
            raise ValueError(
                f"{sample.dataset} {sample.id} {role} dimensions {value.shape} != {expected}"
            )
    return image, primary, fov, secondary


def external_content_manifest(samples: list[ExternalSample]) -> tuple[list[dict[str, object]], str]:
    """Hash all evaluation inputs independently of their enclosing directory."""
    records: list[dict[str, object]] = []
    for sample in sorted(samples, key=lambda item: (item.dataset, item.id)):
        paths = {
            "image": sample.image,
            "primary_mask": sample.primary_mask,
            "fov_mask": sample.fov_mask,
            "secondary_mask": sample.secondary_mask,
        }
        for role, path in paths.items():
            if path is None:
                continue
            payload = path.read_bytes()
            records.append({
                "dataset": sample.dataset,
                "image_id": sample.id,
                "role": role,
                "bytes": len(payload),
                "sha256": sha256(payload).hexdigest(),
            })
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return records, sha256(canonical).hexdigest()
