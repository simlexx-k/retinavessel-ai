"""Build deterministic RetinaVessel AI research-release assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tracked_files(prefix: str) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", prefix],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return [ROOT / line for line in result.stdout.splitlines() if line]


def write_deterministic_zip(output: Path, paths: list[Path]):
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(set(paths)):
            if not path.is_file():
                raise FileNotFoundError(f"Release evidence is missing: {path}")
            relative = path.relative_to(ROOT).as_posix()
            info = ZipInfo(relative, date_time=FIXED_ZIP_TIME)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)


def build(args) -> list[Path]:
    version = args.version.removeprefix("v")
    tag = f"v{version}"
    release_manifest_path = ROOT / "provenance" / "releases" / f"{tag}.json"
    release_manifest = json.loads(release_manifest_path.read_text(encoding="utf-8"))
    if release_manifest["release"] != tag:
        raise ValueError("Release manifest tag does not match --version")

    model_path = Path(args.model).expanduser().resolve()
    sidecar_path = model_path.with_suffix(".json")
    if not model_path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError("Checkpoint and matching JSON sidecar are required")
    model_record = release_manifest["application_model"]
    actual_hash = sha256(model_path)
    if actual_hash != model_record["sha256"]:
        raise ValueError(
            f"Checkpoint hash mismatch: expected {model_record['sha256']}, got {actual_hash}"
        )
    if model_path.stat().st_size != model_record["bytes"]:
        raise ValueError("Checkpoint byte size does not match the release manifest")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if sidecar["checkpoint"]["sha256"] != actual_hash:
        raise ValueError("Checkpoint sidecar does not identify the supplied checkpoint")

    output_dir = Path(args.output).expanduser().resolve() / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    model_output = output_dir / model_record["filename"]
    sidecar_output = output_dir / sidecar_path.name
    shutil.copy2(model_path, model_output)
    shutil.copy2(sidecar_path, sidecar_output)

    evidence_paths = tracked_files("provenance") + tracked_files("docs")
    evidence_paths.extend([
        ROOT / "CITATION.cff",
        ROOT / "LICENSE",
        ROOT / "LICENSE-DOCUMENTATION",
        ROOT / "NOTICE",
        ROOT / "README.md",
        ROOT / "splits" / "fives_seed42.json",
    ])
    evidence_output = output_dir / f"retinavessel-ai-{tag}-evidence.zip"
    write_deterministic_zip(evidence_output, evidence_paths)

    assets = [model_output, sidecar_output, evidence_output]
    for name in release_manifest.get("license_assets", []):
        source = ROOT / name
        if Path(name).name != name or not source.is_file():
            raise ValueError(f"Invalid or missing licence asset: {name}")
        destination = output_dir / name
        shutil.copy2(source, destination)
        assets.append(destination)

    expected_assets = set(release_manifest["planned_assets"])
    actual_assets = {path.name for path in assets} | {"SHA256SUMS.txt"}
    if actual_assets != expected_assets:
        raise ValueError(
            "Built asset set does not match release manifest: "
            f"expected {sorted(expected_assets)}, got {sorted(actual_assets)}"
        )
    checksum_output = output_dir / "SHA256SUMS.txt"
    checksum_output.write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in assets),
        encoding="utf-8",
    )
    assets.append(checksum_output)

    with ZipFile(evidence_output) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise RuntimeError(f"Corrupt evidence member: {corrupt}")
    print(f"built {tag} release assets in {output_dir}")
    for path in assets:
        print(f"  {sha256(path)}  {path.name} ({path.stat().st_size} bytes)")
    return assets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument(
        "--model",
        default="models/lite_robust_seed42_candidate-b48e12f1e17c.pt",
    )
    parser.add_argument("--output", default="dist/release")
    return parser


def main():
    build(build_parser().parse_args())


if __name__ == "__main__":
    main()
