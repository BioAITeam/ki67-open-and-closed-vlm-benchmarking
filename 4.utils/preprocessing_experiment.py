#!/usr/bin/env python3
"""Evaluate deterministic image preprocessing with Qwen3-VL 32B."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib
import numpy as np
import requests
from PIL import Image
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import statistical_model_comparison as statistical


THIS_DIR = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO / "5.results/preprocessing"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    label: str
    statistics_label: str
    path: Path
    identity_path: Path
    benchmark_path: Path
    expected_images: int
    resampling_unit: str


DATASETS = {
    "bcdata": DatasetSpec(
        name="bcdata",
        label="BCData test",
        statistics_label="BCData",
        path=REPO / "1.data_access/data_full_BCData/3.data_processed/test",
        identity_path=REPO / "1.data_access/data_full_BCData/3.data_processed",
        benchmark_path=REPO / "5.results/qwen3vl_32b/bcdata/ki67_results.csv",
        expected_images=402,
        resampling_unit="ROI",
    ),
    "shid": DatasetSpec(
        name="shid",
        label="SHIDC-B-Ki-67 test",
        statistics_label="SHIDC-B-Ki-67",
        path=REPO / "1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Test",
        identity_path=REPO / "1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Test",
        benchmark_path=REPO / "5.results/qwen3vl_32b/shid/ki67_results.csv",
        expected_images=700,
        resampling_unit="patient",
    ),
}

DATASET_NAME = ""
DATASET_LABEL = ""
DATASET_STATISTICS_LABEL = ""
DATASET = Path()
DATASET_IDENTITY_PATH = Path()
VLM_DIR = REPO / "3.vlm_processing"
SYSTEM_PROMPT = VLM_DIR / "system_instruction1.txt"
USER_PROMPT = VLM_DIR / "user_instruction1.txt"
DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "QWEN3VL_MODEL_DIR",
        str(
            Path.home()
            / ".lmstudio/models/lmstudio-community/Qwen3-VL-32B-Instruct-GGUF"
        ),
    )
).expanduser()
DEFAULT_MODEL_FILE = Path(
    os.environ.get(
        "QWEN3VL_MODEL_FILE",
        str(DEFAULT_MODEL_DIR / "Qwen3-VL-32B-Instruct-Q6_K.gguf"),
    )
).expanduser()
DEFAULT_PROJECTOR_FILE = Path(
    os.environ.get(
        "QWEN3VL_PROJECTOR_FILE",
        str(DEFAULT_MODEL_DIR / "mmproj-Qwen3-VL-32B-Instruct-F16.gguf"),
    )
).expanduser()
MODEL_FILE = DEFAULT_MODEL_FILE
PROJECTOR_FILE = DEFAULT_PROJECTOR_FILE
MODEL_SHA256 = "4828ebe1ed6398a1cad8bf7410cf6c7ebd3efe7661a330386a6e06bc0ae63856"
PROJECTOR_SHA256 = "b0784e8bb0fbfb3651af5ad2724fcde3481923f1443eb5ea756e6e011c1a42bd"
RUNTIME = "llama.cpp-linux-x86_64-nvidia-cuda-avx2@1.101.0"
LM_STUDIO_VERSION = "0.3.37+1"
CLASS_THRESHOLDS = (16.0, 30.0)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CSV_FIELDS = [
    "image",
    "condition",
    "predicted",
    "true",
    "absolute_error",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "response_time_sec",
    "attempt_count",
    "finish_reason",
    "predicted_positive_cells",
    "predicted_negative_cells",
    "predicted_total_cells",
    "true_positive_cells",
    "true_negative_cells",
    "true_total_cells",
    "seed",
    "temperature",
    "prompt_set",
    "gpu_offload",
    "physical_gpu",
    "response_sha256",
]

sys.path.insert(0, str(VLM_DIR))
from prediction_parser import extract_predicted_index  # noqa: E402


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    family: str
    params: dict[str, Any]


def build_conditions() -> OrderedDict[str, Condition]:
    values = [
        Condition(
            "resize_256",
            "Resize 256x256",
            "resolution",
            {"width": 256, "height": 256, "interpolation": "INTER_AREA"},
        ),
        Condition(
            "zscore_dataset_rgb",
            "Dataset RGB z-score",
            "normalization",
            {"clip_z": 3.0, "target_range": [0, 255]},
        ),
        Condition(
            "clahe_lab",
            "CLAHE on LAB luminance",
            "contrast",
            {"clip_limit": 2.0, "tile_grid_size": [8, 8]},
        ),
        Condition(
            "gray_world",
            "Gray-world color correction",
            "color",
            {"gain_clip": [0.5, 2.0]},
        ),
        Condition(
            "unsharp_amount_1",
            "Unsharp masking",
            "detail_enhancement",
            {"sigma": 1.0, "amount": 1.0},
        ),
    ]
    return OrderedDict((value.name, value) for value in values)


CONDITIONS = build_conditions()
EXPERIMENT_CONDITIONS = tuple(CONDITIONS)
PREPROCESSING_CONDITIONS = tuple(CONDITIONS)
BENCHMARK_CONDITION = "benchmark_instruction1"
BENCHMARK_LABEL = "Instruction 1 benchmark"


def configure_dataset(name: str) -> DatasetSpec:
    global DATASET_NAME, DATASET_LABEL, DATASET_STATISTICS_LABEL
    global DATASET, DATASET_IDENTITY_PATH
    spec = DATASETS[name]
    DATASET_NAME = spec.name
    DATASET_LABEL = spec.label
    DATASET_STATISTICS_LABEL = spec.statistics_label
    DATASET = spec.path
    DATASET_IDENTITY_PATH = spec.identity_path
    return spec


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def natural_key(path: Path) -> list[Any]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def ensure_output_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(RESULTS_ROOT):
        raise ValueError(f"Output must remain inside {RESULTS_ROOT}: {resolved}")
    return resolved


def list_images(limit: int | None) -> list[Path]:
    images = sorted(
        (
            path
            for path in DATASET.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=natural_key,
    )
    if not images:
        raise RuntimeError(f"No supported images found in {DATASET}")
    selected = images if limit is None else images[:limit]
    for image in selected:
        annotation = image.with_suffix(".json")
        if not annotation.is_file():
            raise FileNotFoundError(f"Annotation not found: {annotation}")
    return selected


def dataset_sha256(images: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for image in images:
        for path in (image, image.with_suffix(".json")):
            digest.update(path.relative_to(DATASET).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(sha256_file(path).encode("ascii"))
            digest.update(b"\0")
    return digest.hexdigest()


def load_ground_truth(annotation: Path) -> dict[str, int | float]:
    rows = json.loads(annotation.read_text(encoding="utf-8"))
    positive = sum(1 for row in rows if row.get("label_id") == 1)
    negative = sum(1 for row in rows if row.get("label_id") == 2)
    total = positive + negative
    return {
        "positive_cells": positive,
        "negative_cells": negative,
        "total_cells": total,
        "index_percent": round(positive / total * 100.0, 2) if total else 0.0,
    }


def load_rgb(image: Path) -> np.ndarray:
    with Image.open(image) as source:
        return np.ascontiguousarray(np.asarray(source.convert("RGB"), dtype=np.uint8))


def compute_rgb_stats(images: Iterable[Path]) -> dict[str, Any]:
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_square_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for image in images:
        pixels = load_rgb(image).reshape(-1, 3).astype(np.float64)
        channel_sum += pixels.sum(axis=0)
        channel_square_sum += np.square(pixels).sum(axis=0)
        pixel_count += len(pixels)
    mean = channel_sum / pixel_count
    variance = np.maximum(channel_square_sum / pixel_count - np.square(mean), 0)
    return {
        "mean_rgb": mean.tolist(),
        "std_rgb": np.sqrt(variance).tolist(),
        "pixel_count": pixel_count,
    }


def apply_condition(
    rgb: np.ndarray,
    condition: Condition,
    dataset_stats: dict[str, Any],
) -> np.ndarray:
    if condition.name == "resize_256":
        return cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    if condition.name == "zscore_dataset_rgb":
        mean = np.asarray(dataset_stats["mean_rgb"], dtype=np.float32)
        std = np.asarray(dataset_stats["std_rgb"], dtype=np.float32)
        clip_z = float(condition.params["clip_z"])
        z = (rgb.astype(np.float32) - mean) / np.maximum(std, 1e-6)
        mapped = (np.clip(z, -clip_z, clip_z) + clip_z) / (2.0 * clip_z)
        return np.rint(mapped * 255.0).clip(0, 255).astype(np.uint8)
    if condition.name == "clahe_lab":
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(
            clipLimit=float(condition.params["clip_limit"]),
            tileGridSize=tuple(condition.params["tile_grid_size"]),
        )
        output = lab.copy()
        output[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(output, cv2.COLOR_LAB2RGB)
    if condition.name == "gray_world":
        image_float = rgb.astype(np.float32)
        means = image_float.reshape(-1, 3).mean(axis=0)
        target = float(means.mean())
        gains = target / np.maximum(means, 1e-6)
        low, high = condition.params["gain_clip"]
        gains = np.clip(gains, float(low), float(high))
        return np.rint(image_float * gains).clip(0, 255).astype(np.uint8)
    if condition.name == "unsharp_amount_1":
        sigma = float(condition.params["sigma"])
        amount = float(condition.params["amount"])
        blurred = cv2.GaussianBlur(
            rgb,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
        sharpened = rgb.astype(np.float32) + amount * (
            rgb.astype(np.float32) - blurred.astype(np.float32)
        )
        return np.rint(sharpened).clip(0, 255).astype(np.uint8)
    raise KeyError(f"Unsupported condition: {condition.name}")


def encode_png(rgb: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(
        ".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3]
    )
    if not success:
        raise RuntimeError("OpenCV failed to encode the transformed image")
    return encoded.tobytes()


def prepare_image(
    image: Path,
    condition: Condition,
    dataset_stats: dict[str, Any],
) -> tuple[bytes, str, dict[str, Any]]:
    source = load_rgb(image)
    output = apply_condition(source, condition, dataset_stats)
    encoded = encode_png(output)
    mime = "image/png"
    audit = {
        "source_shape": list(source.shape),
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "output_min": int(output.min()),
        "output_max": int(output.max()),
        "output_pixel_sha256": sha256_bytes(output.tobytes()),
        "encoded_mime_type": mime,
        "encoded_bytes": len(encoded),
        "encoded_sha256": sha256_bytes(encoded),
    }
    return encoded, mime, audit


def parse_predicted_counts(content: str) -> dict[str, int | None]:
    def last_count(label: str) -> int | None:
        matches = re.findall(
            rf"\b{label}\s+(?:cells|nuclei)\s*:\s*(?:approximately\s*)?(\d+)\b",
            content,
            flags=re.IGNORECASE,
        )
        return int(matches[-1]) if matches else None

    positive = last_count("(?:immuno)?positive")
    negative = last_count("(?:immuno)?negative")
    total = positive + negative if positive is not None and negative is not None else None
    return {
        "positive_cells": positive,
        "negative_cells": negative,
        "total_cells": total,
    }


def response_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("LM Studio returned no choices")
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return "" if content is None else str(content)


def normalize_base_url(value: str) -> str:
    base = value.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def inspect_server(
    session: requests.Session,
    base_url: str,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    response = session.get(f"{base_url}/models", timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    models = payload.get("data") or []
    visible = [str(item.get("id")) for item in models if item.get("id")]
    selected = next((item for item in models if item.get("id") == model), None)
    if selected is None:
        raise RuntimeError(f"Model {model!r} is not served. Visible: {visible}")
    return {"selected_model": selected, "visible_model_ids": visible}


def build_payload(
    image_bytes: bytes,
    mime: str,
    args: argparse.Namespace,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return {
        "model": args.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{encoded}"},
                    },
                ],
            },
        ],
        "temperature": 0,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "stream": False,
    }


def condition_identity(
    condition: Condition,
    images: list[Path],
    dataset_hash: str,
    args: argparse.Namespace,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "dataset": {
            "name": DATASET_NAME,
            "label": DATASET_LABEL,
            "path": str(DATASET_IDENTITY_PATH),
            "image_count": len(images),
            "sha256": dataset_hash,
        },
        "condition": asdict(condition),
        "request": {
            "model": args.model,
            "temperature": 0,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "thinking": False,
            "stream": False,
            "prompt_set": 1,
            "multimodal_order": "system_then_user_text_then_image",
        },
        "execution": {
            "engine": "lmstudio",
            "base_url": args.base_url,
            "context_length": args.context_length,
            "gpu_offload": args.gpu_offload,
            "physical_gpu": str(args.physical_gpu),
            "max_attempts": args.max_attempts,
            "timeout_seconds": args.timeout,
        },
        "software": {
            "lm_studio": LM_STUDIO_VERSION,
            "runtime": RUNTIME,
        },
        "artifacts": {
            "model_file": str(MODEL_FILE),
            "model_quantization": "Q6_K",
            "model_sha256": MODEL_SHA256,
            "projector_file": str(PROJECTOR_FILE),
            "projector_quantization": "F16",
            "projector_sha256": PROJECTOR_SHA256,
            "system_prompt": str(SYSTEM_PROMPT),
            "system_prompt_sha256": sha256_bytes(system_prompt.encode("utf-8")),
            "user_prompt": str(USER_PROMPT),
            "user_prompt_sha256": sha256_bytes(user_prompt.encode("utf-8")),
        },
    }


def prepare_run_config(
    output: Path,
    identity: dict[str, Any],
    server: dict[str, Any],
) -> str:
    fingerprint = canonical_sha256(identity)
    path = output / "run_config.json"
    invocation = {
        "started_at_utc": utc_now(),
        "command": [sys.executable, *sys.argv],
        "server_observation": server,
    }
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("identity_sha256") != fingerprint:
            raise RuntimeError(f"Existing run identity differs: {path}")
        config.setdefault("invocations", []).append(invocation)
        config["status"] = "running"
        config["last_started_at_utc"] = invocation["started_at_utc"]
    else:
        config = {
            "identity": identity,
            "identity_sha256": fingerprint,
            "invocations": [invocation],
            "status": "running",
            "created_at_utc": invocation["started_at_utc"],
            "last_started_at_utc": invocation["started_at_utc"],
        }
    write_json_atomic(path, config)
    return fingerprint


def validate_response(path: Path, fingerprint: str, image: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        metadata = data["preprocessing_metadata"]
        return (
            metadata["run_identity_sha256"] == fingerprint
            and metadata["image"] == image.name
            and metadata["prediction"]["parser_reason"] != "value_not_found"
            and bool(response_content(data).strip())
        )
    except Exception:
        return False


def run_image(
    session: requests.Session,
    image: Path,
    condition: Condition,
    condition_output: Path,
    dataset_stats: dict[str, Any],
    fingerprint: str,
    args: argparse.Namespace,
    system_prompt: str,
    user_prompt: str,
    ordinal: int,
    total: int,
) -> None:
    response_path = condition_output / "responses" / f"{image.stem}.json"
    failure_path = condition_output / "failures" / f"{image.stem}.json"
    if response_path.is_file() and validate_response(response_path, fingerprint, image):
        return

    image_bytes, mime, preprocessing_audit = prepare_image(
        image, condition, dataset_stats
    )
    payload = build_payload(
        image_bytes, mime, args, system_prompt, user_prompt
    )
    truth = load_ground_truth(image.with_suffix(".json"))
    attempts: list[dict[str, Any]] = []
    last_response: dict[str, Any] | None = None

    for attempt in range(1, args.max_attempts + 1):
        attempt_record: dict[str, Any] = {
            "attempt": attempt,
            "started_at_utc": utc_now(),
        }
        started = time.monotonic()
        try:
            response = session.post(
                f"{args.base_url}/chat/completions",
                json=payload,
                timeout=args.timeout,
            )
            elapsed = time.monotonic() - started
            attempt_record.update(
                {"elapsed_seconds": elapsed, "http_status": response.status_code}
            )
            response.raise_for_status()
            data = response.json()
            last_response = data
            content = response_content(data)
            if not content.strip():
                raise RuntimeError("LM Studio returned empty response content")
            prediction = extract_predicted_index(content)
            attempt_record["parse_reason"] = prediction.reason
            if prediction.reason == "value_not_found":
                raise ValueError("Response does not contain a Ki-67 value")
            attempts.append(attempt_record)
            data["preprocessing_metadata"] = {
                "run_identity_sha256": fingerprint,
                "dataset": DATASET_LABEL,
                "condition": condition.name,
                "image": image.name,
                "ordinal": ordinal,
                "expected_images": total,
                "source_image_sha256": sha256_file(image),
                "annotation_sha256": sha256_file(image.with_suffix(".json")),
                "preprocessing": preprocessing_audit,
                "ground_truth": truth,
                "prediction": {
                    "index_percent": prediction.value,
                    "parser_reason": prediction.reason,
                    "parser_raw_value": prediction.raw_value,
                    **parse_predicted_counts(content),
                },
                "elapsed_seconds": elapsed,
                "attempt_count": attempt,
                "attempts": attempts,
                "request": {
                    "model": args.model,
                    "temperature": 0,
                    "seed": args.seed,
                    "max_tokens": args.max_tokens,
                    "thinking": False,
                    "stream": False,
                    "prompt_set": 1,
                },
                "execution": {
                    "engine": "lmstudio",
                    "context_length": args.context_length,
                    "gpu_offload": args.gpu_offload,
                    "physical_gpu": str(args.physical_gpu),
                    "lm_studio": LM_STUDIO_VERSION,
                    "runtime": RUNTIME,
                },
                "completed_at_utc": utc_now(),
            }
            write_json_atomic(response_path, data)
            if failure_path.exists():
                failure_path.unlink()
            print(
                f"[{condition.name}] {ordinal}/{total} {image.name}: "
                f"pred={float(prediction.value):.2f} "
                f"true={float(truth['index_percent']):.2f} "
                f"time={elapsed:.2f}s attempts={attempt}",
                flush=True,
            )
            return
        except Exception as exc:
            attempt_record.setdefault("elapsed_seconds", time.monotonic() - started)
            attempt_record["error"] = f"{type(exc).__name__}: {exc}"
            if not attempts or attempts[-1].get("attempt") != attempt:
                attempts.append(attempt_record)
            if attempt < args.max_attempts:
                time.sleep(min(2 ** (attempt - 1), 15))
                continue
            write_json_atomic(
                failure_path,
                {
                    "dataset": DATASET_LABEL,
                    "condition": condition.name,
                    "image": image.name,
                    "attempts": attempts,
                    "last_response": last_response,
                    "failed_at_utc": utc_now(),
                },
            )
            raise RuntimeError(
                f"Failed {condition.name}/{image.name} after {attempt} attempts"
            ) from exc


def record_to_row(data: dict[str, Any]) -> dict[str, Any]:
    metadata = data["preprocessing_metadata"]
    prediction = metadata["prediction"]
    truth = metadata["ground_truth"]
    usage = data.get("usage") or {}
    choices = data.get("choices") or [{}]
    content = response_content(data)
    predicted = float(prediction["index_percent"])
    true = float(truth["index_percent"])
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "image": metadata["image"],
        "condition": metadata["condition"],
        "predicted": f"{predicted:.2f}",
        "true": f"{true:.2f}",
        "absolute_error": f"{abs(predicted - true):.6f}",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(
            usage.get("total_tokens") or prompt_tokens + completion_tokens
        ),
        "response_time_sec": f"{float(metadata['elapsed_seconds']):.6f}",
        "attempt_count": metadata["attempt_count"],
        "finish_reason": choices[0].get("finish_reason") or "",
        "predicted_positive_cells": prediction.get("positive_cells"),
        "predicted_negative_cells": prediction.get("negative_cells"),
        "predicted_total_cells": prediction.get("total_cells"),
        "true_positive_cells": truth["positive_cells"],
        "true_negative_cells": truth["negative_cells"],
        "true_total_cells": truth["total_cells"],
        "seed": metadata["request"]["seed"],
        "temperature": metadata["request"]["temperature"],
        "prompt_set": metadata["request"]["prompt_set"],
        "gpu_offload": metadata["execution"]["gpu_offload"],
        "physical_gpu": metadata["execution"]["physical_gpu"],
        "response_sha256": sha256_bytes(content.encode("utf-8")),
    }


def collect_records(
    output: Path,
    images: list[Path],
    fingerprint: str,
) -> list[dict[str, Any]]:
    records = []
    for image in images:
        path = output / "responses" / f"{image.stem}.json"
        if not path.is_file() or not validate_response(path, fingerprint, image):
            continue
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def write_condition_outputs(
    output: Path,
    images: list[Path],
    fingerprint: str,
    write_text_outputs: bool,
) -> list[dict[str, Any]]:
    records = collect_records(output, images, fingerprint)
    csv_path = output / "ki67_results.csv"
    temporary = csv_path.with_name(f"{csv_path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(record_to_row(data) for data in records)
    temporary.replace(csv_path)
    write_json_atomic(
        output / "progress.json",
        {
            "completed": len(records),
            "expected": len(images),
            "percent": round(len(records) / len(images) * 100.0, 2),
            "updated_at_utc": utc_now(),
        },
    )
    if write_text_outputs:
        log_lines = []
        response_blocks = []
        for data in records:
            metadata = data["preprocessing_metadata"]
            log_lines.append(
                f"image:{metadata['image']}, "
                f"predicted:{float(metadata['prediction']['index_percent']):.2f}, "
                f"true:{float(metadata['ground_truth']['index_percent']):.2f}, "
                f"time:{float(metadata['elapsed_seconds']):.2f}s"
            )
            response_blocks.append(
                f"\n===== {metadata['image']} =====\n{response_content(data)}\n"
            )
        (output / "ki67_log.txt").write_text(
            "\n".join(log_lines) + ("\n" if log_lines else ""), encoding="utf-8"
        )
        (output / "llm_responses.txt").write_text(
            "".join(response_blocks), encoding="utf-8"
        )
    return records


def ki67_class(values: np.ndarray) -> np.ndarray:
    low, high = CLASS_THRESHOLDS
    return np.where(values < low, 0, np.where(values < high, 1, 2))


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def calculate_metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    true = np.asarray([float(row["true"]) for row in rows], dtype=np.float64)
    predicted = np.asarray(
        [float(row["predicted"]) for row in rows], dtype=np.float64
    )
    errors = predicted - true
    squared = np.square(errors)
    mse = float(np.mean(squared))
    denominator = float(np.sum(np.square(true - np.mean(true))))
    r2 = float(1.0 - np.sum(squared) / denominator) if denominator else math.nan
    true_class = ki67_class(true)
    predicted_class = ki67_class(predicted)
    confusion = np.zeros((3, 3), dtype=int)
    for expected, observed in zip(true_class, predicted_class):
        confusion[int(expected), int(observed)] += 1
    precisions = []
    recalls = []
    f1_values = []
    for index in range(3):
        tp = int(confusion[index, index])
        precision = safe_div(tp, int(confusion[:, index].sum()))
        recall = safe_div(tp, int(confusion[index, :].sum()))
        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(safe_div(2 * precision * recall, precision + recall))
    latency = [float(row["response_time_sec"]) for row in rows]
    attempts = [int(row.get("attempt_count") or 1) for row in rows]
    return {
        "n": len(rows),
        "r2": r2,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": float(np.mean(np.abs(errors))),
        "median_absolute_error": float(np.median(np.abs(errors))),
        "bias_predicted_minus_true": float(np.mean(errors)),
        "accuracy": float(np.mean(true_class == predicted_class)),
        "macro_precision": statistics.fmean(precisions),
        "macro_recall": statistics.fmean(recalls),
        "macro_f1": statistics.fmean(f1_values),
        "mean_response_time_sec": statistics.fmean(latency),
        "total_response_time_sec": sum(latency),
        "prompt_tokens": sum(int(row["prompt_tokens"]) for row in rows),
        "completion_tokens": sum(int(row["completion_tokens"]) for row in rows),
        "total_tokens": sum(int(row["total_tokens"]) for row in rows),
        "total_attempts": sum(attempts),
        "retry_count": sum(max(0, value - 1) for value in attempts),
        "confusion_matrix": confusion.tolist(),
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(output_root: Path, args: argparse.Namespace) -> None:
    spec = DATASETS[DATASET_NAME]
    benchmark_path = spec.benchmark_path
    if not benchmark_path.is_file():
        raise FileNotFoundError(f"Benchmark results not found: {benchmark_path}")
    benchmark_rows = read_csv_rows(benchmark_path)
    if len(benchmark_rows) != spec.expected_images:
        raise RuntimeError(
            f"Expected {spec.expected_images} benchmark rows, found "
            f"{len(benchmark_rows)}"
        )

    frames: dict[str, dict[str, dict[str, str]]] = {
        BENCHMARK_CONDITION: {row["image"]: row for row in benchmark_rows}
    }
    if len(frames[BENCHMARK_CONDITION]) != len(benchmark_rows):
        raise RuntimeError(f"Duplicate benchmark image identifiers: {benchmark_path}")
    benchmark_metrics = calculate_metrics(benchmark_rows)
    metrics_json: dict[str, Any] = {BENCHMARK_CONDITION: benchmark_metrics}
    metric_rows = [
        {
            "condition": BENCHMARK_CONDITION,
            "label": BENCHMARK_LABEL,
            **{
                key: value
                for key, value in benchmark_metrics.items()
                if key != "confusion_matrix"
            },
        }
    ]

    for condition_name in PREPROCESSING_CONDITIONS:
        condition = CONDITIONS[condition_name]
        csv_path = output_root / condition.name / "ki67_results.csv"
        if not csv_path.is_file():
            continue
        rows = read_csv_rows(csv_path)
        if not rows:
            continue
        frames[condition.name] = {row["image"]: row for row in rows}
        if len(frames[condition.name]) != len(rows):
            raise RuntimeError(f"Duplicate image identifiers: {csv_path}")
        values = calculate_metrics(rows)
        metrics_json[condition.name] = values
        metric_rows.append(
            {
                "condition": condition.name,
                "label": condition.label,
                **{key: value for key, value in values.items() if key != "confusion_matrix"},
            }
        )

    with (output_root / "metrics_by_condition.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    write_json_atomic(output_root / "metrics_by_condition.json", metrics_json)

    benchmark = frames[BENCHMARK_CONDITION]
    paired_rows: list[dict[str, Any]] = []
    for condition_name in PREPROCESSING_CONDITIONS:
        condition = CONDITIONS[condition_name]
        candidate = frames.get(condition.name)
        if candidate is None:
            continue
        common = sorted(set(benchmark) & set(candidate))
        if len(common) != len(benchmark) or len(common) != len(candidate):
            raise RuntimeError(
                f"Image sets differ for the benchmark and {condition.name}"
            )
        true = np.asarray([float(benchmark[name]["true"]) for name in common])
        candidate_true = np.asarray([float(candidate[name]["true"]) for name in common])
        if not np.allclose(true, candidate_true, rtol=0.0, atol=1e-8):
            raise RuntimeError(
                f"Reference values differ for the benchmark and {condition.name}"
            )
        benchmark_pred = np.asarray(
            [float(benchmark[name]["predicted"]) for name in common]
        )
        candidate_pred = np.asarray(
            [float(candidate[name]["predicted"]) for name in common]
        )
        groups = statistical.resampling_groups(common, DATASET_STATISTICS_LABEL)
        comparison_id = f"{DATASET_NAME}:{condition.name}"
        delta_ae = np.abs(candidate_pred - true) - np.abs(benchmark_pred - true)
        test = statistical.sign_flip_test(
            delta_ae,
            groups,
            statistical.seeded_rng(
                args.statistics_seed,
                "preprocessing-vs-benchmark-mae",
                comparison_id,
            ),
            args.permutations,
            4096,
        )
        paired_rows.append(
            {
                "condition": condition.name,
                "paired_images": len(common),
                "resampling_unit": spec.resampling_unit,
                "resampling_units": len(np.unique(groups)),
                "benchmark_mae": float(np.mean(np.abs(benchmark_pred - true))),
                "condition_mae": float(np.mean(np.abs(candidate_pred - true))),
                "delta_mae_condition_minus_benchmark": float(np.mean(delta_ae)),
                "randomization_method": test.method,
                "randomization_evaluations": test.evaluations,
                "p_raw": test.pvalue,
            }
        )

    if paired_rows:
        adjusted = statistical.holm_adjust(
            [float(row["p_raw"]) for row in paired_rows]
        )
        for row, value in zip(paired_rows, adjusted):
            row["p_holm"] = value
            row["significant_holm"] = value < 0.05
            row["significant_improvement_holm"] = (
                value < 0.05
                and float(row["delta_mae_condition_minus_benchmark"]) < 0.0
            )
        with (output_root / "paired_statistics_vs_benchmark.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
            writer.writeheader()
            writer.writerows(paired_rows)
        write_json_atomic(
            output_root / "paired_statistics_vs_benchmark.json", paired_rows
        )

    labels = [row["label"] for row in metric_rows]
    mae_values = [float(row["mae"]) for row in metric_rows]
    figure, axis = plt.subplots(figsize=(9, 4.8))
    colors = ["#4d4d4d"] + ["#2878b5"] * (len(labels) - 1)
    axis.bar(labels, mae_values, color=colors)
    axis.set_ylabel("MAE (percentage points)")
    axis.set_title(f"{DATASET_LABEL}: preprocessing comparison")
    axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(output_root / "mae_by_condition.png", dpi=240)
    plt.close(figure)

    expected_images = spec.expected_images
    complete = all(
        condition.name in frames and len(frames[condition.name]) == expected_images
        for condition in (CONDITIONS[name] for name in PREPROCESSING_CONDITIONS)
    ) and len(benchmark) == expected_images
    write_json_atomic(
        output_root / "summary_status.json",
        {
            "dataset": DATASET_LABEL,
            "expected_images_per_condition": expected_images,
            "benchmark_file": str(benchmark_path),
            "conditions": list(PREPROCESSING_CONDITIONS),
            "complete": complete,
            "metrics_file": str(output_root / "metrics_by_condition.csv"),
            "statistics_file": str(
                output_root / "paired_statistics_vs_benchmark.csv"
            ),
            "permutations": args.permutations,
            "statistics_seed": args.statistics_seed,
            "resampling_unit": spec.resampling_unit,
            "statistical_endpoint": "MAE",
            "holm_comparisons": len(PREPROCESSING_CONDITIONS),
            "alpha": 0.05,
            "updated_at_utc": utc_now(),
        },
    )


def run(args: argparse.Namespace) -> None:
    output_root = ensure_output_path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    if not DATASET.is_dir():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")
    for path in (SYSTEM_PROMPT, USER_PROMPT, MODEL_FILE, PROJECTOR_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)
    images = list_images(args.limit)
    if args.limit is None and len(images) != DATASETS[DATASET_NAME].expected_images:
        raise RuntimeError(
            f"Expected {DATASETS[DATASET_NAME].expected_images} images in {DATASET}, "
            f"found {len(images)}"
        )
    system_prompt = SYSTEM_PROMPT.read_text(encoding="utf-8").strip()
    user_prompt = USER_PROMPT.read_text(encoding="utf-8").strip()
    dataset_hash = dataset_sha256(images)
    stats_path = output_root / "dataset_rgb_stats.json"
    if stats_path.is_file():
        dataset_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if dataset_stats.get("dataset_sha256") != dataset_hash:
            raise RuntimeError(f"Dataset statistics identity differs: {stats_path}")
    else:
        print(f"Computing RGB statistics for {len(images)} images", flush=True)
        dataset_stats = {
            "dataset": DATASET_LABEL,
            "dataset_sha256": dataset_hash,
            "image_count": len(images),
            **compute_rgb_stats(images),
            "created_at_utc": utc_now(),
        }
        write_json_atomic(stats_path, dataset_stats)

    args.base_url = normalize_base_url(args.base_url)
    session = requests.Session()
    server = inspect_server(session, args.base_url, args.model, min(args.timeout, 30))
    selected = (
        list(EXPERIMENT_CONDITIONS)
        if args.conditions is None
        else args.conditions
    )
    write_json_atomic(
        output_root / "experiment_config.json",
        {
            "dataset": DATASET_LABEL,
            "dataset_path": str(DATASET),
            "dataset_identity_path": str(DATASET_IDENTITY_PATH),
            "benchmark_file": str(DATASETS[DATASET_NAME].benchmark_path),
            "images": len(images),
            "dataset_sha256": dataset_hash,
            "selected_conditions": selected,
            "all_conditions": [asdict(value) for value in CONDITIONS.values()],
            "model": args.model,
            "quantization": "Q6_K",
            "temperature": 0,
            "seed": args.seed,
            "prompt_set": 1,
            "context_length": args.context_length,
            "gpu_offload": args.gpu_offload,
            "physical_gpu": str(args.physical_gpu),
            "server_observation": server,
            "updated_at_utc": utc_now(),
        },
    )

    for condition_index, condition_name in enumerate(selected, start=1):
        condition = CONDITIONS[condition_name]
        condition_output = output_root / condition.name
        (condition_output / "responses").mkdir(parents=True, exist_ok=True)
        (condition_output / "failures").mkdir(parents=True, exist_ok=True)
        identity = condition_identity(
            condition,
            images,
            dataset_hash,
            args,
            system_prompt,
            user_prompt,
        )
        fingerprint = prepare_run_config(condition_output, identity, server)
        existing = write_condition_outputs(
            condition_output, images, fingerprint, write_text_outputs=False
        )
        completed = {
            data["preprocessing_metadata"]["image"] for data in existing
        }
        print(
            f"Starting {condition.name} ({condition_index}/{len(selected)}): "
            f"{len(completed)}/{len(images)} already complete",
            flush=True,
        )
        for ordinal, image in enumerate(images, start=1):
            if image.name in completed:
                continue
            run_image(
                session,
                image,
                condition,
                condition_output,
                dataset_stats,
                fingerprint,
                args,
                system_prompt,
                user_prompt,
                ordinal,
                len(images),
            )
            completed.add(image.name)
            write_json_atomic(
                condition_output / "progress.json",
                {
                    "completed": len(completed),
                    "expected": len(images),
                    "percent": round(len(completed) / len(images) * 100.0, 2),
                    "updated_at_utc": utc_now(),
                },
            )
        records = write_condition_outputs(
            condition_output, images, fingerprint, write_text_outputs=True
        )
        config_path = condition_output / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["status"] = "complete" if len(records) == len(images) else "incomplete"
        config["completed_at_utc"] = utc_now()
        write_json_atomic(config_path, config)
        if len(records) != len(images):
            raise RuntimeError(
                f"Condition {condition.name} incomplete: {len(records)}/{len(images)}"
            )

    summarize(output_root, args)
    print(f"Experiment complete: {output_root}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate five in-memory preprocessing methods with Qwen3-VL 32B "
            "Q6_K and compare them with its Instruction 1 benchmark results."
        )
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--model", default="qwen3-vl-32b-instruct")
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    parser.add_argument("--projector-file", type=Path, default=DEFAULT_PROJECTOR_FILE)
    parser.add_argument("--physical-gpu")
    parser.add_argument("--gpu-offload", type=float, default=1.0)
    parser.add_argument("--context-length", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--permutations", type=int, default=100000)
    parser.add_argument("--statistics-seed", type=int, default=20260701)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.gpu_offload != 1.0:
        raise ValueError("This protocol requires --gpu-offload 1.0")
    if args.seed != 64:
        raise ValueError("This protocol requires --seed 64")
    if args.context_length != 16384:
        raise ValueError("This protocol requires --context-length 16384")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if not args.summary_only and args.physical_gpu is None:
        parser.error("--physical-gpu is required unless --summary-only is used")
    return args


def main() -> None:
    global MODEL_FILE, PROJECTOR_FILE
    args = parse_args()
    MODEL_FILE = args.model_file.expanduser().resolve()
    PROJECTOR_FILE = args.projector_file.expanduser().resolve()
    configure_dataset(args.dataset)
    args.output = ensure_output_path(
        args.output if args.output is not None else RESULTS_ROOT / args.dataset
    )
    if args.summary_only:
        summarize(args.output, args)
    else:
        run(args)


if __name__ == "__main__":
    main()
