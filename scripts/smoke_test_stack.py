"""End-to-end smoke test through the public Next.js application boundary."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import mimetypes
from pathlib import Path
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import uuid


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path.resolve())


def _request(url: str, *, data: bytes | None = None, headers: dict | None = None,
             timeout: float = 30) -> tuple[bytes, object]:
    request = Request(url, data=data, headers=headers or {})
    with urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers


def _json(url: str, timeout: float = 30) -> dict:
    payload, _ = _request(url, headers={"Accept": "application/json"}, timeout=timeout)
    return json.loads(payload)


def _wait_for_ready(base_url: str, wait_seconds: float) -> dict:
    deadline = time.monotonic() + wait_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            health = _json(f"{base_url}/api/health", timeout=5)
            if health.get("status") == "ready":
                return health
            last_error = RuntimeError(f"unexpected health response: {health}")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
            last_error = error
        time.sleep(1)
    raise RuntimeError(f"application did not become ready within {wait_seconds}s: {last_error}")


def _multipart(image_path: Path) -> tuple[bytes, str]:
    boundary = f"retinavessel-{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    prefix = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
    return prefix + image_path.read_bytes() + suffix, f"multipart/form-data; boundary={boundary}"


def _png_dimensions(payload: bytes) -> tuple[int, int]:
    if len(payload) < 24 or payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("segmentation response is not a valid PNG stream")
    return struct.unpack(">II", payload[16:24])


def run(args) -> dict:
    base_url = args.frontend_url.rstrip("/")
    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"test image does not exist: {image_path}")

    health = _wait_for_ready(base_url, args.wait_seconds)
    homepage, _ = _request(base_url, timeout=30)
    if b"RetinaVessel" not in homepage:
        raise RuntimeError("frontend homepage does not contain the expected application identity")

    models = _json(f"{base_url}/api/models")
    model_id = args.model_id or models.get("default_model")
    registered_models = {
        model.get("id"): model for model in models.get("models", []) if model.get("id")
    }
    if not model_id or model_id not in registered_models:
        raise RuntimeError(f"default/requested model is not registered: {model_id!r}")
    model_metadata = registered_models[model_id]

    body, content_type = _multipart(image_path)
    query = urlencode({
        "model_id": model_id,
        "output": args.output,
        "threshold": args.threshold,
        "overlay_alpha": args.overlay_alpha,
    })
    payload, headers = _request(
        f"{base_url}/api/segment?{query}",
        data=body,
        headers={"Content-Type": content_type, "Accept": "image/png"},
        timeout=args.inference_timeout,
    )
    width, height = _png_dimensions(payload)
    expected_width = int(headers.get("X-Image-Width", 0))
    expected_height = int(headers.get("X-Image-Height", 0))
    if (width, height) != (expected_width, expected_height):
        raise RuntimeError(
            f"PNG dimensions {(width, height)} disagree with headers "
            f"{(expected_width, expected_height)}"
        )
    if headers.get("Content-Type", "").split(";", 1)[0] != "image/png":
        raise RuntimeError(f"unexpected response media type: {headers.get('Content-Type')}")
    if headers.get("X-Model-ID") != model_id:
        raise RuntimeError("response model identity does not match the request")
    if headers.get("X-Research-Only") != "true":
        raise RuntimeError("research-only response marker is missing")

    output_path = Path(args.save).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(payload)
    result = {
        "schema_version": 1,
        "status": "passed",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "frontend_url": base_url,
        "health": health,
        "model_id": model_id,
        "checkpoint_sha256": model_metadata.get("checkpoint_sha256"),
        "architecture": model_metadata.get("architecture"),
        "parameters": model_metadata.get("parameters"),
        "output_mode": args.output,
        "image": _portable_path(image_path),
        "image_sha256": _sha256_bytes(image_path.read_bytes()),
        "result": _portable_path(output_path),
        "result_sha256": _sha256_bytes(payload),
        "result_bytes": len(payload),
        "dimensions": {"width": width, "height": height},
        "inference_ms": float(headers["X-Inference-Ms"]),
        "threshold": float(headers["X-Threshold"]),
    }
    print(json.dumps(result, indent=2))
    if args.report:
        report_path = Path(args.report).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend-url", default="http://127.0.0.1:3000")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model-id")
    parser.add_argument("--output", choices=("overlay", "mask"), default="overlay")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--overlay-alpha", type=float, default=.45)
    parser.add_argument("--save", default="outputs/stack_smoke_overlay.png")
    parser.add_argument("--report", help="Optional JSON acceptance record")
    parser.add_argument("--wait-seconds", type=float, default=180)
    parser.add_argument("--inference-timeout", type=float, default=300)
    return parser


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
