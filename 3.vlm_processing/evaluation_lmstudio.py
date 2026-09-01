from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import matplotlib
import requests

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prediction_parser import (
    Ki67Prediction,
    extract_predicted_index,
    format_prediction_log,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "qwen3-vl-32b-instruct"
DEFAULT_BASE_URL = os.environ.get(
    "LMSTUDIO_BASE_URL", "http://127.0.0.1:1235/v1"
)
DEFAULT_API_KEY = os.environ.get("LMSTUDIO_API_KEY", "lm-studio")
DEFAULT_TIMEOUT_SEC = float(os.environ.get("LMSTUDIO_TIMEOUT_SEC", "900"))
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024
DEFAULT_MAX_ATTEMPTS = 3
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CSV_FIELDS = [
    "image",
    "predicted",
    "true",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "response_time_sec",
    "done_reason",
    "predicted_positive_cells",
    "predicted_negative_cells",
    "predicted_total_cells",
    "true_positive_cells",
    "true_negative_cells",
    "true_total_cells",
    "server_total_time_sec",
    "server_load_time_sec",
    "server_prompt_eval_time_sec",
    "server_generation_time_sec",
    "completion_tokens_per_sec",
    "attempt_count",
    "seed",
    "temperature",
    "prompt_set",
    "response_sha256",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_version(package_name: str) -> str:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "unknown"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_identity(
    path_value: str | None,
    expected_sha256: str | None,
) -> dict[str, Any] | None:
    if path_value is None:
        if expected_sha256 is not None:
            raise ValueError("An expected SHA-256 requires its artifact path")
        return None
    path = Path(path_value).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Artifact not found: {path}")
    actual_sha256 = sha256_file(path)
    if (
        expected_sha256 is not None
        and actual_sha256.lower() != expected_sha256.lower()
    ):
        raise ValueError(
            f"Artifact SHA-256 mismatch for {path}: "
            f"expected={expected_sha256.lower()}, actual={actual_sha256}"
        )
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": actual_sha256,
    }


def lmstudio_settings_identity(
    path_value: str | None,
    expected_max_dimension: int | None,
) -> dict[str, Any] | None:
    if path_value is None:
        if expected_max_dimension is not None:
            raise ValueError(
                "--image-max-dimension requires --lmstudio-settings"
            )
        return None
    path = Path(path_value).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"LM Studio settings not found: {path}")
    settings = json.loads(path.read_text(encoding="utf-8"))
    image_inputs = settings.get("chat", {}).get("imageInputs", {})
    relevant_settings = {
        "userMaxImageDimensionPixelsEnabled": image_inputs.get(
            "userMaxImageDimensionPixelsEnabled"
        ),
        "userMaxImageDimensionPixels": image_inputs.get(
            "userMaxImageDimensionPixels"
        ),
        "ignoreModelPreferredMaxImageDimension": image_inputs.get(
            "ignoreModelPreferredMaxImageDimension"
        ),
    }
    if expected_max_dimension is not None:
        enabled = relevant_settings["userMaxImageDimensionPixelsEnabled"] is True
        actual = relevant_settings["userMaxImageDimensionPixels"]
        if not enabled or actual != expected_max_dimension:
            raise ValueError(
                "LM Studio must enforce an internal image limit of "
                f"{expected_max_dimension}px in {path}; "
                f"enabled={enabled}, value={actual}"
            )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "image_inputs": relevant_settings,
    }


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def calculate_ground_truth(annotation_path: Path) -> dict[str, int | float]:
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    positive = sum(1 for item in annotations if item.get("label_id") == 1)
    negative = sum(1 for item in annotations if item.get("label_id") == 2)
    total = positive + negative
    index = round((positive / total) * 100, 2) if total else 0.0
    return {
        "positive_cells": positive,
        "negative_cells": negative,
        "total_cells": total,
        "index_percent": index,
    }


def parse_predicted_counts(content: str) -> dict[str, int | None]:
    patterns = {
        "positive_cells": r"(?:immuno)?positive\s+(?:cells|nuclei)",
        "negative_cells": r"(?:immuno)?negative\s+(?:cells|nuclei)",
    }
    values: dict[str, int | None] = {}
    for key, pattern in patterns.items():
        matches = re.findall(
            rf"\b{pattern}\s*:\s*(?:approximately\s*)?(\d+)\b",
            content,
            flags=re.IGNORECASE,
        )
        values[key] = int(matches[-1]) if matches else None
    positive = values["positive_cells"]
    negative = values["negative_cells"]
    values["total_cells"] = (
        positive + negative
        if positive is not None and negative is not None
        else None
    )
    return values


def image_mime_type(image: Path) -> str:
    if image.suffix.lower() in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if image.suffix.lower() == ".png":
        return "image/png"
    raise ValueError(f"Unsupported image extension: {image.suffix}")


def instruction_paths(instruction_set: int) -> tuple[Path, Path]:
    system_path = THIS_DIR / f"system_instruction{instruction_set}.txt"
    user_path = THIS_DIR / f"user_instruction{instruction_set}.txt"
    if not system_path.is_file() or not user_path.is_file():
        raise FileNotFoundError(
            f"Clinical instruction set {instruction_set} is incomplete: "
            f"{system_path}, {user_path}"
        )
    return system_path, user_path


def select_images(dataset: Path, image_names: list[str] | None) -> list[Path]:
    if image_names is None:
        images = sorted(
            path
            for path in dataset.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    else:
        if len(image_names) != len(set(image_names)):
            raise ValueError("--image values must not be repeated")
        images = []
        for name in image_names:
            if Path(name).name != name:
                raise ValueError(f"--image must be a file name: {name}")
            image = (dataset / name).resolve()
            if not image.is_file():
                raise FileNotFoundError(f"Image not found: {image}")
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported image extension: {image.suffix}")
            images.append(image)
    if not images:
        raise RuntimeError(f"No supported images found in {dataset}")
    return images


def dataset_sha256(dataset: Path, images: list[Path]) -> str:
    digest = hashlib.sha256()
    for image in images:
        annotation = dataset / f"{image.stem}.json"
        for path in (image, annotation):
            digest.update(path.relative_to(dataset).as_posix().encode("utf-8"))
            digest.update(b"\0")
            if path.is_file():
                digest.update(sha256_file(path).encode("ascii"))
            else:
                digest.update(b"MISSING")
            digest.update(b"\0")
    return digest.hexdigest()


def normalized_base_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    return value if value.endswith("/v1") else f"{value}/v1"


def response_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("LM Studio returned no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "".join(parts)
    return "" if content is None else str(content)


def model_observation(
    session: requests.Session,
    base_url: str,
    model_name: str,
    timeout_sec: float,
) -> dict[str, Any]:
    response = session.get(f"{base_url}/models", timeout=timeout_sec)
    response.raise_for_status()
    payload = response.json()
    models = payload.get("data") or []
    visible = [str(item.get("id")) for item in models if item.get("id")]
    selected = next(
        (item for item in models if item.get("id") == model_name), None
    )
    if selected is None:
        raise RuntimeError(
            f"Model '{model_name}' is not served at {base_url}. "
            f"Visible models: {', '.join(visible) or 'none'}"
        )
    return {"selected_model": selected, "visible_model_ids": visible}


def identity_sha256(identity: dict[str, Any]) -> str:
    serialized = json.dumps(
        identity, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256_bytes(serialized)


def prepare_run_config(
    path: Path,
    identity: dict[str, Any],
    observation: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    fingerprint = identity_sha256(identity)
    invocation = {
        "started_at_utc": utc_now(),
        "command": [sys.executable, *sys.argv],
        "server_observation": observation,
    }
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("identity_sha256") != fingerprint:
            raise RuntimeError(
                "Run configuration does not match the existing output "
                f"directory: {path.parent}"
            )
        config.setdefault("invocations", []).append(invocation)
        config["status"] = "running"
        config["last_started_at_utc"] = invocation["started_at_utc"]
    else:
        config = {
            "schema_version": 2,
            "identity": identity,
            "identity_sha256": fingerprint,
            "invocations": [invocation],
            "status": "running",
            "created_at_utc": invocation["started_at_utc"],
            "last_started_at_utc": invocation["started_at_utc"],
        }
    write_json_atomic(path, config)
    return config, fingerprint


def build_payload(
    image: Path,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    seed: int | None,
    max_tokens: int,
) -> dict[str, Any]:
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:{image_mime_type(image)};base64,{encoded}"
                            )
                        },
                    },
                ],
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = seed
    return payload


def run_image(
    session: requests.Session,
    base_url: str,
    image: Path,
    annotation: Path,
    response_path: Path,
    failure_path: Path,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    prompt_set: int,
    temperature: float,
    seed: int | None,
    max_tokens: int,
    timeout_sec: float,
    max_attempts: int,
    run_fingerprint: str,
    execution: dict[str, Any],
) -> dict[str, Any]:
    image_bytes = image.read_bytes()
    truth = calculate_ground_truth(annotation)
    payload = build_payload(
        image=image,
        model_name=model_name,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        seed=seed,
        max_tokens=max_tokens,
    )
    attempts: list[dict[str, Any]] = []
    last_response: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        attempt_record: dict[str, Any] = {
            "attempt": attempt,
            "started_at_utc": utc_now(),
        }
        started = time.monotonic()
        try:
            response = session.post(
                f"{base_url}/chat/completions",
                json=payload,
                timeout=timeout_sec,
            )
            elapsed = time.monotonic() - started
            attempt_record["elapsed_seconds"] = elapsed
            attempt_record["http_status"] = response.status_code
            attempt_record["response_headers"] = dict(response.headers)
            response.raise_for_status()
            data = response.json()
            last_response = data
            content = response_content(data)
            if not content.strip():
                raise RuntimeError("LM Studio returned empty response content")
            prediction = extract_predicted_index(content)
            attempt_record["parse_reason"] = prediction.reason
            if prediction.reason == "value_not_found":
                raise ValueError("The response does not contain a Ki-67 value")
            attempts.append(attempt_record)
            counts = parse_predicted_counts(content)
            data["evaluation_metadata"] = {
                "run_identity_sha256": run_fingerprint,
                "engine": "lmstudio",
                "image": image.name,
                "image_sha256": sha256_bytes(image_bytes),
                "annotation_sha256": sha256_file(annotation),
                "ground_truth": truth,
                "prediction": {
                    "index_percent": prediction.value,
                    "parser_reason": prediction.reason,
                    "parser_raw_value": prediction.raw_value,
                    **counts,
                },
                "elapsed_seconds": elapsed,
                "attempt_count": attempt,
                "attempts": attempts,
                "request": {
                    "model": model_name,
                    "temperature": temperature,
                    "seed": seed,
                    "max_tokens": max_tokens,
                    "stream": False,
                    "prompt_set": prompt_set,
                    "multimodal_order": "system_then_user_text_then_native_image",
                },
                "execution": execution,
                "completed_at_utc": utc_now(),
            }
            write_json_atomic(response_path, data)
            return data
        except Exception as exc:
            attempt_record.setdefault(
                "elapsed_seconds", time.monotonic() - started
            )
            attempt_record["error"] = f"{type(exc).__name__}: {exc}"
            if not attempts or attempts[-1].get("attempt") != attempt:
                attempts.append(attempt_record)
            if attempt < max_attempts:
                time.sleep(min(2 ** (attempt - 1), 15))
                continue
            failure = {
                "engine": "lmstudio",
                "image": image.name,
                "attempts": attempts,
                "last_response": last_response,
                "failed_at_utc": utc_now(),
            }
            write_json_atomic(failure_path, failure)
            raise RuntimeError(
                f"Failed {image.name} after {attempt} attempts"
            ) from exc
    raise AssertionError("unreachable")


def read_successful_records(
    output_dir: Path,
    images: list[Path],
    run_fingerprint: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for image in images:
        path = output_dir / "responses" / f"{image.stem}.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            record_metadata = data["evaluation_metadata"]
            if (
                record_metadata.get("run_identity_sha256") != run_fingerprint
                or record_metadata.get("image") != image.name
                or record_metadata.get("prediction", {}).get("parser_reason")
                == "value_not_found"
            ):
                continue
            response_content(data)
            records.append(data)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return records


def numeric_stat(stats: dict[str, Any], *keys: str) -> float | str:
    for key in keys:
        value = stats.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return ""


def csv_row(data: dict[str, Any]) -> dict[str, Any]:
    record_metadata = data["evaluation_metadata"]
    prediction = record_metadata["prediction"]
    truth = record_metadata["ground_truth"]
    request = record_metadata["request"]
    usage = data.get("usage") or {}
    stats = data.get("stats") or {}
    choices = data.get("choices") or [{}]
    content = response_content(data)
    elapsed = float(record_metadata["elapsed_seconds"])
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(
        usage.get("total_tokens") or prompt_tokens + completion_tokens
    )
    throughput = completion_tokens / elapsed if elapsed > 0 else 0.0
    return {
        "image": record_metadata["image"],
        "predicted": f"{float(prediction['index_percent']):.2f}",
        "true": f"{float(truth['index_percent']):.2f}",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "response_time_sec": f"{elapsed:.6f}",
        "done_reason": choices[0].get("finish_reason") or "",
        "predicted_positive_cells": prediction.get("positive_cells"),
        "predicted_negative_cells": prediction.get("negative_cells"),
        "predicted_total_cells": prediction.get("total_cells"),
        "true_positive_cells": truth["positive_cells"],
        "true_negative_cells": truth["negative_cells"],
        "true_total_cells": truth["total_cells"],
        "server_total_time_sec": numeric_stat(stats, "total_time"),
        "server_load_time_sec": numeric_stat(stats, "load_time"),
        "server_prompt_eval_time_sec": numeric_stat(
            stats, "prompt_processing_time", "prompt_eval_time"
        ),
        "server_generation_time_sec": numeric_stat(
            stats, "generation_time", "eval_time"
        ),
        "completion_tokens_per_sec": f"{throughput:.6f}",
        "attempt_count": record_metadata["attempt_count"],
        "seed": "" if request.get("seed") is None else request["seed"],
        "temperature": request["temperature"],
        "prompt_set": request["prompt_set"],
        "response_sha256": sha256_bytes(content.encode("utf-8")),
    }


def write_aggregate_outputs(
    output_dir: Path,
    images: list[Path],
    run_fingerprint: str,
) -> list[dict[str, Any]]:
    records = read_successful_records(output_dir, images, run_fingerprint)
    csv_path = output_dir / "ki67_results.csv"
    csv_temp = csv_path.with_name(f"{csv_path.name}.tmp")
    with csv_temp.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_row(data) for data in records)
    csv_temp.replace(csv_path)

    log_lines: list[str] = []
    prediction_lines: list[str] = []
    response_blocks: list[str] = []
    for data in records:
        record_metadata = data["evaluation_metadata"]
        prediction_data = record_metadata["prediction"]
        prediction = Ki67Prediction(
            value=float(prediction_data["index_percent"]),
            reason=prediction_data.get("parser_reason"),
            raw_value=prediction_data.get("parser_raw_value"),
        )
        image_name = record_metadata["image"]
        log_lines.append(
            f"image:{image_name}, predicted:{prediction.value:.2f}, "
            f"true:{float(record_metadata['ground_truth']['index_percent']):.2f}, "
            f"time:{float(record_metadata['elapsed_seconds']):.2f}s"
        )
        prediction_line = format_prediction_log(image_name, prediction)
        if prediction_line is not None:
            prediction_lines.append(prediction_line)
        response_blocks.append(
            f"\n===== {image_name} =====\n{response_content(data)}\n"
        )

    text_outputs = {
        "ki67_log.txt": "\n".join(log_lines) + ("\n" if log_lines else ""),
        "ki67_log_prediction.txt": "\n".join(prediction_lines)
        + ("\n" if prediction_lines else ""),
        "llm_responses.txt": "".join(response_blocks),
    }
    for name, content in text_outputs.items():
        path = output_dir / name
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)

    progress = {
        "completed": len(records),
        "expected": len(images),
        "percent": round(len(records) / len(images) * 100, 2),
        "updated_at_utc": utc_now(),
    }
    write_json_atomic(output_dir / "progress.json", progress)
    return records


def write_plot(
    output_dir: Path,
    records: list[dict[str, Any]],
    model_name: str,
) -> None:
    if not records:
        return
    true_values = [
        float(data["evaluation_metadata"]["ground_truth"]["index_percent"])
        for data in records
    ]
    predicted_values = [
        float(data["evaluation_metadata"]["prediction"]["index_percent"])
        for data in records
    ]
    safe_model = model_name.replace("/", "_").replace(":", "_")
    plt.figure(figsize=(6, 6))
    plt.scatter(true_values, predicted_values, marker="x", alpha=0.7)
    plt.plot([0, 100], [0, 100], "r--", linewidth=1)
    plt.xlabel("True Ki-67 (%)")
    plt.ylabel("Predicted Ki-67 (%)")
    plt.title(f"Ki-67 Predicted vs True ({model_name})")
    plt.tight_layout()
    plt.savefig(
        output_dir / f"ki67_pred_vs_true_{safe_model}.png", dpi=300
    )
    plt.close()


def output_directory(
    model_name: str,
    output_parent: Path | None,
    resume_dir: Path | None,
) -> Path:
    if resume_dir is not None:
        resolved = resume_dir.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Output directory not found: {resolved}")
        return resolved
    base = output_parent.resolve() if output_parent else THIS_DIR
    base.mkdir(parents=True, exist_ok=True)
    safe_model = model_name.replace("/", "_").replace(":", "_")
    timestamp = datetime.now().strftime("%d_%m_%Y_%H_%M_%S_%f")
    resolved = base / f"output_lmstudio_{safe_model}_{timestamp}"
    resolved.mkdir(parents=True)
    return resolved


def main(args: argparse.Namespace) -> Path:
    dataset = Path(args.dataset).resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    if args.temperature < 0:
        raise ValueError("temperature must be non-negative")
    if args.max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if args.timeout <= 0:
        raise ValueError("timeout must be greater than zero")
    if args.max_attempts <= 0:
        raise ValueError("max_attempts must be greater than zero")
    if args.pause < 0:
        raise ValueError("pause must be non-negative")
    if args.image_max_dimension is not None and args.image_max_dimension <= 0:
        raise ValueError("image_max_dimension must be greater than zero")

    output_parent = (
        Path(args.output_parent).resolve() if args.output_parent else None
    )
    resume_dir = Path(args.resume).resolve() if args.resume else None
    output_dir = output_directory(args.model, output_parent, resume_dir)
    run_config_path = output_dir / "run_config.json"
    if (
        resume_dir is not None
        and any(output_dir.iterdir())
        and not run_config_path.is_file()
    ):
        raise RuntimeError(
            "Cannot resume a non-empty legacy directory without run_config.json"
        )
    responses_dir = output_dir / "responses"
    failures_dir = output_dir / "failures"
    responses_dir.mkdir(exist_ok=True)
    failures_dir.mkdir(exist_ok=True)

    base_url = normalized_base_url(args.base_url)
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {args.api_key}",
            "Content-Type": "application/json",
        }
    )
    observation = model_observation(
        session=session,
        base_url=base_url,
        model_name=args.model,
        timeout_sec=args.timeout,
    )
    system_path, user_path = instruction_paths(args.prompt_set)
    system_prompt = system_path.read_text(encoding="utf-8").strip()
    user_prompt = user_path.read_text(encoding="utf-8").strip()
    images = select_images(dataset, args.image)

    model_record = observation["selected_model"]
    model_artifact = artifact_identity(
        args.model_file, args.expected_model_sha256
    )
    projector_artifact = artifact_identity(
        args.projector_file, args.expected_projector_sha256
    )
    lmstudio_settings = lmstudio_settings_identity(
        args.lmstudio_settings, args.image_max_dimension
    )
    model_identity = {
        key: model_record.get(key)
        for key in (
            "id",
            "object",
            "owned_by",
            "publisher",
            "arch",
            "quantization",
            "compatibility_type",
            "max_context_length",
        )
        if key in model_record
    }
    execution = {
        "base_url": base_url,
        "physical_gpu": args.physical_gpu,
        "context_length": args.context_length,
        "gpu_offload": args.gpu_offload,
        "lmstudio_version": args.lmstudio_version,
        "runtime": args.runtime,
    }
    if lmstudio_settings is not None:
        execution["lmstudio_settings"] = lmstudio_settings
    identity = {
        "engine": "lmstudio",
        "dataset": {
            "path": str(dataset),
            "images": [image.name for image in images],
            "image_count": len(images),
            "sha256": dataset_sha256(dataset, images),
        },
        "model": {
            "requested_name": args.model,
            "served_identity": model_identity,
            "model_artifact": model_artifact,
            "projector_artifact": projector_artifact,
        },
        "generation": {
            "temperature": args.temperature,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "stream": False,
            "thinking": False,
        },
        "prompts": {
            "set": args.prompt_set,
            "system_path": str(system_path),
            "system_sha256": sha256_file(system_path),
            "user_path": str(user_path),
            "user_sha256": sha256_file(user_path),
        },
        "execution": execution,
        "software": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "requests": package_version("requests"),
        },
        "artifacts_sha256": {
            "evaluation_lmstudio.py": sha256_file(Path(__file__).resolve()),
            "prediction_parser.py": sha256_file(
                THIS_DIR / "prediction_parser.py"
            ),
        },
    }
    run_config, fingerprint = prepare_run_config(
        run_config_path, identity, observation
    )
    records = write_aggregate_outputs(output_dir, images, fingerprint)
    completed_names = {
        data["evaluation_metadata"]["image"] for data in records
    }
    pending = [image for image in images if image.name not in completed_names]
    failures: list[str] = []

    print(f"--- LM Studio endpoint: {base_url} ---", flush=True)
    print(f"--- Model: {args.model} ---", flush=True)
    print(
        "--- Configuration: "
        f"temperature={args.temperature}, "
        f"seed={'omitted' if args.seed is None else args.seed}, "
        f"max_tokens={args.max_tokens}, instruction_set={args.prompt_set} ---",
        flush=True,
    )
    print(
        f"--- Images: expected={len(images)}, "
        f"completed={len(records)}, pending={len(pending)} ---",
        flush=True,
    )

    for ordinal, image in enumerate(pending, 1):
        annotation = dataset / f"{image.stem}.json"
        if not annotation.is_file():
            failures.append(image.name)
            write_json_atomic(
                failures_dir / f"{image.stem}.json",
                {
                    "engine": "lmstudio",
                    "image": image.name,
                    "error": f"Annotation not found: {annotation}",
                    "failed_at_utc": utc_now(),
                },
            )
            print(f"[ERROR] {image.name}: annotation missing", flush=True)
            continue
        try:
            data = run_image(
                session=session,
                base_url=base_url,
                image=image,
                annotation=annotation,
                response_path=responses_dir / f"{image.stem}.json",
                failure_path=failures_dir / f"{image.stem}.json",
                model_name=args.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                prompt_set=args.prompt_set,
                temperature=args.temperature,
                seed=args.seed,
                max_tokens=args.max_tokens,
                timeout_sec=args.timeout,
                max_attempts=args.max_attempts,
                run_fingerprint=fingerprint,
                execution=execution,
            )
            records = write_aggregate_outputs(output_dir, images, fingerprint)
            result = data["evaluation_metadata"]
            print(
                f"[OK] {ordinal}/{len(pending)} {image.name} -> "
                f"Pred: {float(result['prediction']['index_percent']):.2f}% "
                f"(Time: {float(result['elapsed_seconds']):.2f}s)",
                flush=True,
            )
        except Exception as exc:
            failures.append(image.name)
            print(f"[ERROR] {image.name}: {exc}", flush=True)
        if args.pause:
            time.sleep(args.pause)

    records = write_aggregate_outputs(output_dir, images, fingerprint)
    write_plot(output_dir, records, args.model)
    completed_names = {
        data["evaluation_metadata"]["image"] for data in records
    }
    missing = sorted(image.name for image in images if image.name not in completed_names)
    run_config["last_finished_at_utc"] = utc_now()
    run_config["result"] = {
        "expected_images": len(images),
        "completed_images": len(records),
        "failures_this_invocation": failures,
        "missing_images": missing,
    }
    run_config["status"] = "complete" if not missing else "incomplete"
    write_json_atomic(run_config_path, run_config)
    print(f"--- Output: {output_dir} ---", flush=True)
    if missing:
        raise RuntimeError(
            f"Evaluation incomplete: {len(missing)} of {len(images)} images remain"
        )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Ki-67 images with a local LM Studio VLM."
    )
    parser.add_argument("dataset")
    parser.add_argument("output_parent", nargs="?", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="Process one named image; repeat the option for a fixed subset.",
    )
    parser.add_argument("--resume")
    parser.add_argument(
        "--instruction-set",
        dest="prompt_set",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Clinical instruction set (1, 2, or 3).",
    )
    parser.add_argument(
        "--prompt-set",
        dest="prompt_set",
        type=int,
        choices=(1, 2, 3),
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed. The validated Qwen3 protocol omits this field.",
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS
    )
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--gpu-offload", default=None)
    parser.add_argument(
        "--physical-gpu",
        default=os.environ.get("BENCHMARK_GPU_PHYSICAL"),
    )
    parser.add_argument("--lmstudio-version", default=None)
    parser.add_argument("--runtime", default=None)
    parser.add_argument("--lmstudio-settings", default=None)
    parser.add_argument("--image-max-dimension", type=int, default=None)
    parser.add_argument("--model-file", default=None)
    parser.add_argument("--projector-file", default=None)
    parser.add_argument("--expected-model-sha256", default=None)
    parser.add_argument("--expected-projector-sha256", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    fatal_error_path: Path | None = None
    try:
        arguments = parse_args()
        if arguments.resume:
            fatal_error_path = Path(arguments.resume).resolve() / "FATAL_ERROR_LOG.txt"
        elif arguments.output_parent:
            fatal_error_path = (
                Path(arguments.output_parent).resolve() / "FATAL_ERROR_LOG.txt"
            )
        main(arguments)
    except Exception:
        error_message = traceback.format_exc()
        print(f"\nCRITICAL FAILURE:\n{error_message}", flush=True)
        if fatal_error_path is not None:
            fatal_error_path.parent.mkdir(parents=True, exist_ok=True)
            fatal_error_path.write_text(error_message, encoding="utf-8")
        sys.exit(1)
