from pathlib import Path

import numpy as np
from PIL import Image

from retinavessel.external_data import (
    external_content_manifest,
    load_chase_db1,
    load_hrf,
    read_external_sample,
)


def _save_rgb(path: Path, shape: tuple[int, int] = (32, 48)) -> None:
    array = np.full((*shape, 3), 100, dtype=np.uint8)
    Image.fromarray(array).save(path)


def _save_mask(path: Path, shape: tuple[int, int] = (32, 48)) -> None:
    array = np.zeros(shape, dtype=np.uint8)
    array[8:24, 23:25] = 255
    Image.fromarray(array).save(path)


def make_hrf(root: Path) -> Path:
    for directory in ("images", "manual1", "mask"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for suffix in ("h", "dr", "g"):
        for number in range(1, 16):
            name = f"{number:02d}_{suffix}"
            _save_rgb(root / "images" / f"{name}.jpg")
            _save_mask(root / "manual1" / f"{name}.tif")
            fov = np.full((32, 48), 255, dtype=np.uint8)
            Image.fromarray(fov).save(root / "mask" / f"{name}_mask.tif")
    return root


def make_chase(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for subject in range(1, 15):
        for eye in ("L", "R"):
            name = f"Image_{subject:02d}{eye}"
            _save_rgb(root / f"{name}.jpg")
            _save_mask(root / f"{name}_1stHO.png")
            _save_mask(root / f"{name}_2ndHO.png")
    return root


def test_hrf_loader_uses_manual1_and_published_fov(tmp_path):
    samples = load_hrf(make_hrf(tmp_path / "nested" / "hrf"))
    assert len(samples) == 45
    assert {sample.group for sample in samples} == {
        "healthy", "diabetic_retinopathy", "glaucoma"
    }
    assert all(sample.fov_mask is not None for sample in samples)
    assert all(sample.secondary_mask is None for sample in samples)
    image, primary, fov, secondary = read_external_sample(samples[0])
    assert image.size == (48, 32)
    assert primary.shape == (32, 48)
    assert fov is not None and fov.all()
    assert secondary is None


def test_chase_loader_keeps_both_eyes_and_observers(tmp_path):
    samples = load_chase_db1(make_chase(tmp_path / "nested" / "CHASEDB1"))
    assert len(samples) == 28
    assert len({sample.subject_id for sample in samples}) == 14
    assert {sample.eye for sample in samples} == {"L", "R"}
    assert all(sample.fov_mask is None for sample in samples)
    assert all(sample.secondary_mask is not None for sample in samples)
    _, primary, fov, secondary = read_external_sample(samples[0])
    assert fov is None
    assert secondary is not None and np.array_equal(primary, secondary)


def test_external_content_manifest_is_path_independent_and_sensitive(tmp_path):
    first = load_chase_db1(make_chase(tmp_path / "first"))
    second = load_chase_db1(make_chase(tmp_path / "second"))
    records_a, digest_a = external_content_manifest(first)
    records_b, digest_b = external_content_manifest(second)
    assert records_a == records_b
    assert digest_a == digest_b
    _save_mask(second[0].primary_mask, shape=(32, 48))
    changed = np.asarray(Image.open(second[0].primary_mask).convert("L")).copy()
    changed[0, 0] = 255
    Image.fromarray(changed).save(second[0].primary_mask)
    _, digest_changed = external_content_manifest(second)
    assert digest_changed != digest_a
