from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
REPO_ROOT = THIS_DIR.parent
LMSTUDIO_ROOT_VALUE = os.environ.get("LMSTUDIO_ROOT")
LMSTUDIO_ROOT = (
    Path(LMSTUDIO_ROOT_VALUE).expanduser() if LMSTUDIO_ROOT_VALUE else None
)
LMSTUDIO_HOME = LMSTUDIO_ROOT / "home" if LMSTUDIO_ROOT else Path.home()
DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "QWEN3VL_MODEL_DIR",
        str(
            LMSTUDIO_HOME
            / ".lmstudio/models/lmstudio-community/Qwen3-VL-32B-Instruct-GGUF"
        ),
    )
).expanduser()
DEFAULT_RESULT_ROOT = REPO_ROOT / "5.results/qwen3vl_32b_few_shot"
DEFAULT_MODEL = "qwen3-vl-32b-instruct"
DEFAULT_BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1235/v1")
DEFAULT_API_KEY = os.environ.get("LMSTUDIO_API_KEY", "lm-studio")
DEFAULT_TIMEOUT_SEC = float(os.environ.get("LMSTUDIO_TIMEOUT_SEC", "900"))
DEFAULT_TEMPERATURE = 0.0
DEFAULT_SEED = 64
DEFAULT_MAX_TOKENS = 1024
DEFAULT_CONTEXT_LENGTH = 16384
DEFAULT_IMAGE_MAX_DIMENSION = 640
DEFAULT_MAX_ATTEMPTS = 3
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
DEFAULT_MODEL_SHA256 = "4828ebe1ed6398a1cad8bf7410cf6c7ebd3efe7661a330386a6e06bc0ae63856"
DEFAULT_PROJECTOR_SHA256 = "b0784e8bb0fbfb3651af5ad2724fcde3481923f1443eb5ea756e6e011c1a42bd"
DEFAULT_LMS_COMMAND = Path(
    os.environ.get(
        "LMS_COMMAND",
        str(LMSTUDIO_ROOT / "lms.sh") if LMSTUDIO_ROOT else "lms",
    )
).expanduser()
DEFAULT_LMSTUDIO_SETTINGS = Path(
    os.environ.get(
        "LMSTUDIO_SETTINGS",
        str(LMSTUDIO_HOME / ".config/LM Studio/settings.json"),
    )
).expanduser()
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EXPECTED_DEMONSTRATION_SEQUENCE = (
    ("bcdata", "low"),
    ("shid", "low"),
    ("bcdata", "low"),
    ("shid", "low"),
    ("bcdata", "medium"),
    ("shid", "medium"),
    ("bcdata", "medium"),
    ("shid", "medium"),
    ("bcdata", "high"),
    ("shid", "high"),
    ("bcdata", "high"),
    ("shid", "high"),
)

FEW_SHOT_CASES: list[dict[str, str]] = [
    {"source_dataset": dataset, "image": "", "annotation": ""}
    for dataset, _ in EXPECTED_DEMONSTRATION_SEQUENCE
]

FEW_SHOT_SYSTEM_ADDENDUM = """
The conversation contains twelve expert-labeled demonstration exchanges followed by one target case. Six demonstrations come from BCData training data and six come from SHIDC-B-Ki-67 training data. Within each dataset, the demonstrations include two low, two medium, and two high Ki-67 cases. The assistant responses in the twelve demonstrations are immutable reference annotations reconstructed from expert cell labels. Use the demonstrations as examples of the visual task and required response format. Do not revise, discuss, or reproduce the demonstration answers. Analyze only the image in the final target message and return one answer for that target using the required output contract.
""".strip()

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
    "few_shot_count",
    "few_shot_manifest_sha256",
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


def canonical_sha256(value: Any) -> str:
    serialized = json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256_bytes(serialized)


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_text_atomic(path: Path, value: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def normalized_base_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    return value if value.endswith("/v1") else f"{value}/v1"


def image_mime_type(image: Path) -> str:
    suffix = image.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    raise ValueError(f"Unsupported image extension: {image.suffix}")


def data_url(image: Path) -> str:
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    return f"data:{image_mime_type(image)};base64,{encoded}"


def instruction_paths(instruction_set: int) -> tuple[Path, Path]:
    system_path = THIS_DIR / f"system_instruction{instruction_set}.txt"
    user_path = THIS_DIR / f"user_instruction{instruction_set}.txt"
    if not system_path.is_file() or not user_path.is_file():
        raise FileNotFoundError(
            f"Clinical instruction set {instruction_set} is incomplete: "
            f"{system_path}, {user_path}"
        )
    return system_path, user_path


def calculate_ground_truth(annotation_path: Path) -> dict[str, int | float]:
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    if not isinstance(annotations, list):
        raise ValueError(f"Annotation must contain a JSON list: {annotation_path}")
    positive = sum(1 for item in annotations if item.get("label_id") == 1)
    negative = sum(1 for item in annotations if item.get("label_id") == 2)
    total = positive + negative
    index = (positive / total) * 100 if total else 0.0
    return {
        "positive_cells": positive,
        "negative_cells": negative,
        "total_cells": total,
        "index_percent_unrounded": index,
        "index_percent": round(index, 2),
    }


def ki67_class(index_percent: float) -> str:
    if index_percent < 16.0:
        return "low"
    if index_percent < 30.0:
        return "medium"
    return "high"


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


def demonstration_response(truth: dict[str, int | float], prompt_set: int) -> str:
    positive = int(truth["positive_cells"])
    negative = int(truth["negative_cells"])
    total = int(truth["total_cells"])
    index = float(truth["index_percent"])
    ratio = positive / total if total else 0.0
    if prompt_set == 1:
        return "\n".join(
            [
                f"Positive cells: {positive}",
                f"Negative cells: {negative}",
                f"Proliferation Index = ({positive})/({positive}+{negative})",
                f"Proliferation Index = ({positive})/({total})",
                f"Proliferation Index = {ratio:.6f}",
                f"Proliferation Index = {ratio:.6f} * 100",
                f"Proliferation Index: {index:.2f}%",
            ]
        )
    if prompt_set == 2:
        return "\n".join(
            [
                f"Immunopositive cells: {positive}",
                f"Immunonegative cells: {negative}",
                f"Ki-67 Index = ({positive} / {total}) x 100",
                f"Ki-67 Index: {index:.2f}%",
            ]
        )
    return "\n".join(
        [
            f"Positive cells: {positive}",
            f"Negative cells: {negative}",
            f"Total cells: {total}",
            f"Ki-67 Calculation: ({positive} / {total}) x 100",
            f"Ki-67 Index: {index:.2f}%",
        ]
    )


def load_demonstration_records(
    dataset_key: str,
    demonstrations_json: Path | None,
) -> tuple[list[dict[str, Any]], str]:
    if demonstrations_json is None:
        return [dict(item) for item in FEW_SHOT_CASES], "embedded_dictionary"
    path = demonstrations_json.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Demonstration configuration not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("demonstrations", payload.get(dataset_key))
    if not isinstance(payload, list):
        raise ValueError(
            "The demonstration JSON must be a list or a dictionary containing "
            f"a '{dataset_key}' list"
        )
    return [dict(item) for item in payload], str(path)


def resolve_record_path(value: Any, field: str, ordinal: int) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Few-shot demonstration {ordinal} has an empty '{field}' path"
        )
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Few-shot demonstration {ordinal} {field} not found: {path}"
        )
    return path


def prepare_demonstrations(
    records: list[dict[str, Any]],
    prompt_set: int,
) -> list[dict[str, Any]]:
    if len(records) != 12:
        raise ValueError(
            f"Exactly twelve demonstrations are required; found {len(records)}"
        )
    demonstrations: list[dict[str, Any]] = []
    seen_images: set[Path] = set()
    for ordinal, record in enumerate(records, 1):
        source_dataset = str(record.get("source_dataset", "")).strip().lower()
        if source_dataset not in {"bcdata", "shid"}:
            raise ValueError(
                f"Few-shot demonstration {ordinal} has an invalid source_dataset: "
                f"{source_dataset or 'empty'}"
            )
        image = resolve_record_path(record.get("image"), "image", ordinal)
        annotation = resolve_record_path(
            record.get("annotation"), "annotation", ordinal
        )
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported demonstration image: {image}")
        if annotation.suffix.lower() != ".json":
            raise ValueError(f"Demonstration annotation must be JSON: {annotation}")
        if image in seen_images:
            raise ValueError(f"Repeated demonstration image: {image}")
        seen_images.add(image)
        truth = calculate_ground_truth(annotation)
        if int(truth["total_cells"]) == 0:
            raise ValueError(f"Demonstration has no labeled cells: {annotation}")
        class_name = ki67_class(float(truth["index_percent_unrounded"]))
        demonstrations.append(
            {
                "ordinal": ordinal,
                "source_dataset": source_dataset,
                "image": image,
                "annotation": annotation,
                "image_sha256": sha256_file(image),
                "annotation_sha256": sha256_file(annotation),
                "class": class_name,
                "ground_truth": truth,
                "assistant_response": demonstration_response(truth, prompt_set),
            }
        )
    sequence = tuple(
        (item["source_dataset"], item["class"]) for item in demonstrations
    )
    if sequence != EXPECTED_DEMONSTRATION_SEQUENCE:
        raise ValueError(
            "Demonstrations must follow the required interleaved dataset/class "
            f"sequence; found {sequence}"
        )
    counts = Counter(sequence)
    expected_counts = Counter(
        {
            (dataset, class_name): 2
            for dataset in ("bcdata", "shid")
            for class_name in ("low", "medium", "high")
        }
    )
    if counts != expected_counts:
        raise ValueError(f"Invalid demonstration class balance: {dict(counts)}")
    return demonstrations


def demonstration_manifest(demonstrations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "ordinal": item["ordinal"],
            "source_dataset": item["source_dataset"],
            "image": str(item["image"]),
            "annotation": str(item["annotation"]),
            "image_sha256": item["image_sha256"],
            "annotation_sha256": item["annotation_sha256"],
            "class": item["class"],
            "ground_truth": item["ground_truth"],
            "assistant_response": item["assistant_response"],
        }
        for item in demonstrations
    ]


def message_structure_manifest(
    demonstrations: list[dict[str, Any]],
    system_path: Path,
    user_path: Path,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {
            "position": 1,
            "role": "system",
            "case": "shared_instructions",
            "content_sources": [
                str(system_path),
                "FEW_SHOT_SYSTEM_ADDENDUM",
            ],
        }
    ]
    position = 2
    for item in demonstrations:
        case = f"demonstration_{item['ordinal']}"
        messages.extend(
            [
                {
                    "position": position,
                    "role": "user",
                    "case": case,
                    "image": str(item["image"]),
                    "image_sha256": item["image_sha256"],
                    "source_dataset": item["source_dataset"],
                    "class": item["class"],
                },
                {
                    "position": position + 1,
                    "role": "assistant",
                    "case": case,
                    "annotation": str(item["annotation"]),
                    "annotation_sha256": item["annotation_sha256"],
                    "response": item["assistant_response"],
                },
            ]
        )
        position += 2
    messages.append(
        {
            "position": position,
            "role": "user",
            "case": "target",
            "text_source": str(user_path),
            "image": "one image from targets_manifest.json per request",
        }
    )
    return {
        "schema_version": 1,
        "message_count_per_request": len(messages),
        "image_count_per_request": len(demonstrations) + 1,
        "pairing_rule": (
            "Each demonstration user image is paired with the immediately "
            "following assistant reference response. The final user image is "
            "the only target to predict."
        ),
        "messages": messages,
    }


def target_subject(image: Path, dataset_key: str) -> str | None:
    if dataset_key != "shid":
        return None
    match = re.match(r"^(p\d+)_", image.stem, flags=re.IGNORECASE)
    return match.group(1).lower() if match else None


def select_targets(
    target: Path,
    image_names: list[str] | None,
    limit: int | None,
) -> list[Path]:
    resolved = target.expanduser().resolve()
    if resolved.is_file():
        if image_names is not None:
            raise ValueError("--image cannot be used when target is a single file")
        if limit is not None:
            raise ValueError("--limit cannot be used when target is a single file")
        if resolved.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported target image: {resolved}")
        return [resolved]
    if not resolved.is_dir():
        raise FileNotFoundError(f"Target image or directory not found: {resolved}")
    if image_names is None:
        images = sorted(
            (
                path
                for path in resolved.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda path: path.name,
        )
    else:
        if len(image_names) != len(set(image_names)):
            raise ValueError("--image values must not be repeated")
        images = []
        for name in image_names:
            if Path(name).name != name:
                raise ValueError(f"--image must be a file name: {name}")
            image = (resolved / name).resolve()
            if not image.is_file():
                raise FileNotFoundError(f"Target image not found: {image}")
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported target image: {image}")
            images.append(image)
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be greater than zero")
        images = images[:limit]
    if not images:
        raise RuntimeError(f"No target images found in {resolved}")
    return images


def target_annotation(image: Path) -> Path | None:
    path = image.with_suffix(".json")
    return path if path.is_file() else None


def target_manifest(images: list[Path], dataset_key: str) -> list[dict[str, Any]]:
    manifest = []
    for image in images:
        annotation = target_annotation(image)
        manifest.append(
            {
                "image": str(image),
                "image_sha256": sha256_file(image),
                "annotation": str(annotation) if annotation else None,
                "annotation_sha256": sha256_file(annotation) if annotation else None,
                "subject": target_subject(image, dataset_key),
            }
        )
    return manifest


def validate_no_target_leakage(
    demonstrations: list[dict[str, Any]],
    targets: list[Path],
    dataset_key: str,
    require_subject_disjoint: bool,
) -> dict[str, Any]:
    demonstration_paths = {item["image"] for item in demonstrations}
    overlap = [str(path) for path in targets if path in demonstration_paths]
    if overlap:
        raise ValueError(f"Demonstration images cannot be target images: {overlap}")
    demonstration_hashes = {
        item["image_sha256"]: str(item["image"]) for item in demonstrations
    }
    hash_overlap = [
        {
            "target": str(path),
            "demonstration": demonstration_hashes[target_hash],
            "sha256": target_hash,
        }
        for path in targets
        if (target_hash := sha256_file(path)) in demonstration_hashes
    ]
    if hash_overlap:
        raise ValueError(
            "Demonstration and target image content overlap: "
            + json.dumps(hash_overlap, ensure_ascii=False)
        )
    demonstration_subjects = {
        subject
        for item in demonstrations
        if (subject := target_subject(item["image"], dataset_key)) is not None
    }
    target_subjects = {
        subject
        for image in targets
        if (subject := target_subject(image, dataset_key)) is not None
    }
    subject_overlap = sorted(demonstration_subjects & target_subjects)
    if require_subject_disjoint and subject_overlap:
        raise ValueError(
            "Demonstration and target subjects overlap: "
            + ", ".join(subject_overlap)
        )
    return {
        "exact_image_overlap": [],
        "image_sha256_overlap": [],
        "demonstration_subjects": sorted(demonstration_subjects),
        "target_subjects": sorted(target_subjects),
        "subject_overlap": subject_overlap,
        "subject_disjoint_required": require_subject_disjoint,
    }


def build_messages(
    demonstrations: list[dict[str, Any]],
    target: Path,
    system_prompt: str,
    user_prompt: str,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": f"{system_prompt}\n\n{FEW_SHOT_SYSTEM_ADDENDUM}",
        }
    ]
    for item in demonstrations:
        messages.extend(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Demonstration {item['ordinal']} of 12 from "
                                f"{item['source_dataset']}. "
                                "This image is paired with the following "
                                "expert-verified reference response."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url(item["image"])},
                        },
                    ],
                },
                {"role": "assistant", "content": item["assistant_response"]},
            ]
        )
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Target case. Analyze only this final image and return "
                        "one answer for it. " + user_prompt
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": data_url(target)},
                },
            ],
        }
    )
    return messages


def response_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("LM Studio returned no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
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
    selected = next((item for item in models if item.get("id") == model_name), None)
    if selected is None:
        visible = [str(item.get("id")) for item in models if item.get("id")]
        raise RuntimeError(
            f"Model '{model_name}' is not served at {base_url}. "
            f"Visible models: {', '.join(visible) or 'none'}"
        )
    return selected


def lms_port(base_url: str) -> int:
    parsed = urlparse(normalized_base_url(base_url))
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("This evaluator accepts only a local LM Studio endpoint")
    return parsed.port or 1234


def lms_loaded_model_observation(
    lms_command: Path,
    base_url: str,
    model_name: str,
    required_context_length: int,
) -> dict[str, Any]:
    command = [str(lms_command), "ps", "--json", "--port", str(lms_port(base_url))]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(
            f"Unable to inspect LM Studio with {' '.join(command)}: {result.stderr.strip()}"
        )
    try:
        models = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from lms ps: {result.stdout[:500]}") from exc
    selected = next(
        (item for item in models if item.get("identifier") == model_name), None
    )
    if selected is None:
        raise RuntimeError(f"Loaded LM Studio model not found: {model_name}")
    context_length = int(selected.get("contextLength") or 0)
    if context_length < required_context_length:
        raise RuntimeError(
            f"LM Studio loaded context is {context_length}; "
            f"few-shot inference requires at least {required_context_length}"
        )
    quantization = selected.get("quantization") or {}
    if quantization.get("name") != "Q6_K":
        raise RuntimeError(
            f"Expected Q6_K, found {quantization.get('name') or 'unknown'}"
        )
    if selected.get("vision") is not True:
        raise RuntimeError("The loaded model is not exposed as a vision model")
    return {"command": command, "selected": selected, "stderr": result.stderr.strip()}


def verify_lmstudio_settings(path: Path, expected_dimension: int) -> dict[str, Any]:
    resolved = path.resolve()
    settings = json.loads(resolved.read_text(encoding="utf-8"))
    image_inputs = settings.get("chat", {}).get("imageInputs", {})
    enabled = image_inputs.get("userMaxImageDimensionPixelsEnabled") is True
    actual = image_inputs.get("userMaxImageDimensionPixels")
    if not enabled or actual != expected_dimension:
        raise RuntimeError(
            f"LM Studio must enforce an internal image limit of "
            f"{expected_dimension}px in {resolved}; enabled={enabled}, value={actual}"
        )
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "image_inputs": image_inputs,
    }


def verify_artifact(path: Path, expected_sha256: str) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Artifact not found: {resolved}")
    actual_sha256 = sha256_file(resolved)
    if actual_sha256 != expected_sha256.lower():
        raise RuntimeError(
            f"Artifact SHA-256 mismatch for {resolved}: "
            f"expected={expected_sha256.lower()}, actual={actual_sha256}"
        )
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": actual_sha256,
    }


def build_payload(
    messages: list[dict[str, Any]],
    model_name: str,
    temperature: float,
    seed: int | None,
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = seed
    return payload


def run_target(
    session: requests.Session,
    base_url: str,
    target: Path,
    demonstrations: list[dict[str, Any]],
    system_prompt: str,
    user_prompt: str,
    args: argparse.Namespace,
    run_fingerprint: str,
    few_shot_sha256: str,
    response_path: Path,
    failure_path: Path,
) -> dict[str, Any]:
    messages = build_messages(
        demonstrations, target, system_prompt, user_prompt
    )
    payload = build_payload(
        messages,
        args.model,
        args.temperature,
        None if args.omit_seed else args.seed,
        args.max_tokens,
    )
    annotation = target_annotation(target)
    truth = calculate_ground_truth(annotation) if annotation else None
    attempts: list[dict[str, Any]] = []
    last_response: dict[str, Any] | None = None
    for attempt in range(1, args.max_attempts + 1):
        attempt_record: dict[str, Any] = {
            "attempt": attempt,
            "started_at_utc": utc_now(),
        }
        started = time.monotonic()
        response: requests.Response | None = None
        try:
            response = session.post(
                f"{base_url}/chat/completions",
                json=payload,
                timeout=args.timeout,
            )
            elapsed = time.monotonic() - started
            attempt_record["elapsed_seconds"] = elapsed
            attempt_record["http_status"] = response.status_code
            if not response.ok:
                attempt_record["response_body"] = response.text[:2000]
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
                "schema_version": 1,
                "run_identity_sha256": run_fingerprint,
                "engine": "lmstudio",
                "protocol": "twelve_shot_balanced_two_datasets",
                "dataset_key": args.dataset_key,
                "image": target.name,
                "image_path": str(target),
                "image_sha256": sha256_file(target),
                "annotation": str(annotation) if annotation else None,
                "annotation_sha256": sha256_file(annotation) if annotation else None,
                "ground_truth": truth,
                "prediction": {
                    "index_percent": prediction.value,
                    "parser_reason": prediction.reason,
                    "parser_raw_value": prediction.raw_value,
                    **counts,
                },
                "few_shot_count": len(demonstrations),
                "few_shot_manifest_sha256": few_shot_sha256,
                "elapsed_seconds": elapsed,
                "attempt_count": attempt,
                "attempts": attempts,
                "request": {
                    "model": args.model,
                    "temperature": args.temperature,
                    "seed": None if args.omit_seed else args.seed,
                    "max_tokens": args.max_tokens,
                    "stream": False,
                    "prompt_set": args.prompt_set,
                    "message_count": len(messages),
                    "image_count": len(demonstrations) + 1,
                    "multimodal_order": (
                        "system_then_twelve_user_image_assistant_reference_pairs_"
                        "then_target_user_image"
                    ),
                },
                "execution": {
                    "base_url": base_url,
                    "physical_gpu": args.physical_gpu,
                    "context_length": args.context_length,
                    "gpu_offload": args.gpu_offload,
                    "internal_image_max_dimension_pixels": (
                        args.image_max_dimension
                    ),
                },
                "completed_at_utc": utc_now(),
            }
            write_json_atomic(response_path, data)
            return data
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
                    "engine": "lmstudio",
                    "protocol": "twelve_shot_balanced_two_datasets",
                    "image": target.name,
                    "attempts": attempts,
                    "last_response": last_response,
                    "failed_at_utc": utc_now(),
                },
            )
            raise RuntimeError(
                f"Failed {target.name} after {attempt} attempts"
            ) from exc
    raise AssertionError("unreachable")


def successful_records(
    output_dir: Path,
    targets: list[Path],
    run_fingerprint: str,
) -> list[dict[str, Any]]:
    records = []
    for target in targets:
        response_path = output_dir / "responses" / f"{target.stem}.json"
        if not response_path.is_file():
            continue
        try:
            data = json.loads(response_path.read_text(encoding="utf-8"))
            evaluation = data["evaluation_metadata"]
            if (
                evaluation.get("run_identity_sha256") != run_fingerprint
                or evaluation.get("image_path") != str(target)
                or evaluation.get("prediction", {}).get("parser_reason")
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
    evaluation = data["evaluation_metadata"]
    prediction = evaluation["prediction"]
    truth = evaluation.get("ground_truth") or {}
    request = evaluation["request"]
    usage = data.get("usage") or {}
    stats = data.get("stats") or {}
    choices = data.get("choices") or [{}]
    content = response_content(data)
    elapsed = float(evaluation["elapsed_seconds"])
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(
        usage.get("total_tokens") or prompt_tokens + completion_tokens
    )
    throughput = completion_tokens / elapsed if elapsed > 0 else 0.0
    true_index = truth.get("index_percent")
    return {
        "image": evaluation["image"],
        "predicted": f"{float(prediction['index_percent']):.2f}",
        "true": "" if true_index is None else f"{float(true_index):.2f}",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "response_time_sec": f"{elapsed:.6f}",
        "done_reason": choices[0].get("finish_reason") or "",
        "predicted_positive_cells": prediction.get("positive_cells"),
        "predicted_negative_cells": prediction.get("negative_cells"),
        "predicted_total_cells": prediction.get("total_cells"),
        "true_positive_cells": truth.get("positive_cells"),
        "true_negative_cells": truth.get("negative_cells"),
        "true_total_cells": truth.get("total_cells"),
        "server_total_time_sec": numeric_stat(stats, "total_time"),
        "server_load_time_sec": numeric_stat(stats, "load_time"),
        "server_prompt_eval_time_sec": numeric_stat(
            stats, "prompt_processing_time", "prompt_eval_time"
        ),
        "server_generation_time_sec": numeric_stat(
            stats, "generation_time", "eval_time"
        ),
        "completion_tokens_per_sec": f"{throughput:.6f}",
        "attempt_count": evaluation["attempt_count"],
        "seed": "" if request.get("seed") is None else request["seed"],
        "temperature": request["temperature"],
        "prompt_set": request["prompt_set"],
        "few_shot_count": evaluation["few_shot_count"],
        "few_shot_manifest_sha256": evaluation["few_shot_manifest_sha256"],
        "response_sha256": sha256_bytes(content.encode("utf-8")),
    }


def write_aggregate_outputs(
    output_dir: Path,
    targets: list[Path],
    run_fingerprint: str,
) -> list[dict[str, Any]]:
    records = successful_records(output_dir, targets, run_fingerprint)
    csv_path = output_dir / "ki67_results.csv"
    temporary = csv_path.with_name(f"{csv_path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_row(data) for data in records)
    temporary.replace(csv_path)

    log_lines: list[str] = []
    prediction_lines: list[str] = []
    response_blocks: list[str] = []
    for data in records:
        evaluation = data["evaluation_metadata"]
        prediction_data = evaluation["prediction"]
        prediction = Ki67Prediction(
            value=float(prediction_data["index_percent"]),
            reason=prediction_data.get("parser_reason"),
            raw_value=prediction_data.get("parser_raw_value"),
        )
        truth = evaluation.get("ground_truth") or {}
        true_text = (
            "NA"
            if truth.get("index_percent") is None
            else f"{float(truth['index_percent']):.2f}"
        )
        log_lines.append(
            f"image:{evaluation['image']}, predicted:{prediction.value:.2f}, "
            f"true:{true_text}, time:{float(evaluation['elapsed_seconds']):.2f}s"
        )
        prediction_line = format_prediction_log(evaluation["image"], prediction)
        if prediction_line is not None:
            prediction_lines.append(prediction_line)
        response_blocks.append(
            f"\n===== {evaluation['image']} =====\n{response_content(data)}\n"
        )
    write_text_atomic(
        output_dir / "ki67_log.txt",
        "\n".join(log_lines) + ("\n" if log_lines else ""),
    )
    write_text_atomic(
        output_dir / "ki67_log_prediction.txt",
        "\n".join(prediction_lines) + ("\n" if prediction_lines else ""),
    )
    write_text_atomic(output_dir / "llm_responses.txt", "".join(response_blocks))
    write_json_atomic(
        output_dir / "progress.json",
        {
            "completed": len(records),
            "expected": len(targets),
            "percent": round(len(records) / len(targets) * 100, 2),
            "updated_at_utc": utc_now(),
        },
    )
    return records


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def metric_class(value: float) -> int:
    if value < 16.0:
        return 0
    if value < 30.0:
        return 1
    return 2


def calculate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [data for data in records if data["evaluation_metadata"].get("ground_truth")]
    if not labeled:
        return {"n": 0, "status": "no_labeled_targets"}
    truths = [
        float(data["evaluation_metadata"]["ground_truth"]["index_percent"])
        for data in labeled
    ]
    predictions = [
        float(data["evaluation_metadata"]["prediction"]["index_percent"])
        for data in labeled
    ]
    errors = [prediction - truth for truth, prediction in zip(truths, predictions)]
    mse = statistics.fmean(error * error for error in errors)
    mean_truth = statistics.fmean(truths)
    sst = sum((truth - mean_truth) ** 2 for truth in truths)
    sse = sum(error * error for error in errors)
    confusion = [[0, 0, 0] for _ in range(3)]
    for truth, prediction in zip(truths, predictions):
        confusion[metric_class(truth)][metric_class(prediction)] += 1
    precisions = []
    recalls = []
    f1_scores = []
    per_class = {}
    for index, name in enumerate(("low", "medium", "high")):
        true_positive = confusion[index][index]
        predicted_count = sum(confusion[row][index] for row in range(3))
        support = sum(confusion[index])
        precision = safe_div(true_positive, predicted_count)
        recall = safe_div(true_positive, support)
        f1 = safe_div(2 * precision * recall, precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_count": predicted_count,
        }
    latencies = [float(data["evaluation_metadata"]["elapsed_seconds"]) for data in labeled]
    rows = [csv_row(data) for data in labeled]
    return {
        "n": len(labeled),
        "r2": None if sst == 0 else 1.0 - sse / sst,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": statistics.fmean(abs(error) for error in errors),
        "accuracy": sum(confusion[index][index] for index in range(3)) / len(labeled),
        "macro_precision": statistics.fmean(precisions),
        "macro_recall": statistics.fmean(recalls),
        "macro_f1": statistics.fmean(f1_scores),
        "latency_seconds": statistics.fmean(latencies),
        "total_prompt_tokens": sum(int(row["prompt_tokens"]) for row in rows),
        "total_completion_tokens": sum(int(row["completion_tokens"]) for row in rows),
        "mean_prompt_tokens": statistics.fmean(int(row["prompt_tokens"]) for row in rows),
        "mean_completion_tokens": statistics.fmean(
            int(row["completion_tokens"]) for row in rows
        ),
        "confusion_matrix_rows_true_columns_predicted": confusion,
        "per_class": per_class,
    }


def write_plot(output_dir: Path, records: list[dict[str, Any]]) -> None:
    labeled = [data for data in records if data["evaluation_metadata"].get("ground_truth")]
    if not labeled:
        return
    truths = [
        float(data["evaluation_metadata"]["ground_truth"]["index_percent"])
        for data in labeled
    ]
    predictions = [
        float(data["evaluation_metadata"]["prediction"]["index_percent"])
        for data in labeled
    ]
    plt.figure(figsize=(6, 6))
    plt.scatter(truths, predictions, marker="x", alpha=0.7)
    plt.plot([0, 100], [0, 100], "r--", linewidth=1)
    plt.xlabel("True Ki-67 (%)")
    plt.ylabel("Predicted Ki-67 (%)")
    plt.title("Qwen3-VL 32B twelve-shot: predicted vs true")
    plt.tight_layout()
    plt.savefig(output_dir / "ki67_pred_vs_true.png", dpi=300)
    plt.close()


def output_directory(args: argparse.Namespace, target: Path) -> Path:
    if args.output_dir:
        resolved = Path(args.output_dir).expanduser().resolve()
    elif target.resolve().is_file():
        resolved = DEFAULT_RESULT_ROOT / args.dataset_key / f"single_{target.stem}"
    else:
        resolved = DEFAULT_RESULT_ROOT / args.dataset_key
    resolved = resolved.resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"Output must remain inside {REPO_ROOT}: {resolved}")
    return resolved


def prepare_run_config(
    path: Path,
    identity: dict[str, Any],
    server_observation: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    fingerprint = canonical_sha256(identity)
    invocation = {
        "started_at_utc": utc_now(),
        "command": [sys.executable, *sys.argv],
        "server_observation": server_observation,
    }
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("identity_sha256") != fingerprint:
            raise RuntimeError(
                "Run configuration does not match the existing output directory: "
                f"{path.parent}"
            )
        config.setdefault("invocations", []).append(invocation)
        config["status"] = "running"
        config["last_started_at_utc"] = invocation["started_at_utc"]
    else:
        config = {
            "schema_version": 1,
            "identity": identity,
            "identity_sha256": fingerprint,
            "invocations": [invocation],
            "status": "running",
            "created_at_utc": invocation["started_at_utc"],
            "last_started_at_utc": invocation["started_at_utc"],
        }
    write_json_atomic(path, config)
    return config, fingerprint


def validate_arguments(args: argparse.Namespace) -> None:
    if args.temperature < 0:
        raise ValueError("--temperature must be non-negative")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be greater than zero")
    if args.timeout <= 0:
        raise ValueError("--timeout must be greater than zero")
    if args.max_attempts <= 0:
        raise ValueError("--max-attempts must be greater than zero")
    if args.pause < 0:
        raise ValueError("--pause must be non-negative")
    if args.context_length < DEFAULT_CONTEXT_LENGTH:
        raise ValueError(
            f"--context-length must be at least {DEFAULT_CONTEXT_LENGTH} for thirteen images"
        )
    if args.image_max_dimension <= 0:
        raise ValueError("--image-max-dimension must be greater than zero")
    if args.physical_gpu is not None and not re.fullmatch(r"[0-7]", args.physical_gpu):
        raise ValueError("--physical-gpu must be an index from 0 to 7")
    if not args.validate_only and args.physical_gpu is None:
        raise ValueError("--physical-gpu is required for inference provenance")
    if args.validate_only and not args.output_dir:
        raise ValueError("--validate-only requires an explicit --output-dir under the repo")


def main(args: argparse.Namespace) -> Path:
    validate_arguments(args)
    target_input = Path(args.target)
    targets = select_targets(target_input, args.image, args.limit)
    output_dir = output_directory(args, target_input)

    demonstrations_json = (
        Path(args.demonstrations_json) if args.demonstrations_json else None
    )
    raw_demonstrations, demonstration_source = load_demonstration_records(
        args.dataset_key, demonstrations_json
    )
    demonstrations = prepare_demonstrations(raw_demonstrations, args.prompt_set)
    demos_manifest = demonstration_manifest(demonstrations)
    few_shot_sha256 = canonical_sha256(demos_manifest)
    leakage = validate_no_target_leakage(
        demonstrations,
        targets,
        args.dataset_key,
        args.require_subject_disjoint,
    )
    targets_manifest = target_manifest(targets, args.dataset_key)
    system_path, user_path = instruction_paths(args.prompt_set)
    system_prompt = system_path.read_text(encoding="utf-8").strip()
    user_prompt = user_path.read_text(encoding="utf-8").strip()

    settings_observation = verify_lmstudio_settings(
        Path(args.lmstudio_settings), args.image_max_dimension
    )
    if args.skip_artifact_verification:
        artifacts: dict[str, Any] = {
            "verification_skipped": True,
            "model_path": str(Path(args.model_file).resolve()),
            "projector_path": str(Path(args.projector_file).resolve()),
        }
    else:
        artifacts = {
            "verification_skipped": False,
            "model": verify_artifact(
                Path(args.model_file), args.expected_model_sha256
            ),
            "projector": verify_artifact(
                Path(args.projector_file), args.expected_projector_sha256
            ),
        }

    base_url = normalized_base_url(args.base_url)
    server_observation: dict[str, Any] | None = None
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {args.api_key}",
            "Content-Type": "application/json",
        }
    )
    if not args.validate_only:
        api_model = model_observation(
            session, base_url, args.model, args.timeout
        )
        loaded_model = lms_loaded_model_observation(
            Path(args.lms_command),
            base_url,
            args.model,
            args.context_length,
        )
        server_observation = {
            "openai_compatible_model": api_model,
            "lms_ps": loaded_model,
        }

    identity = {
        "engine": "lmstudio",
        "protocol": {
            "name": "twelve_shot_balanced_two_datasets",
            "demonstration_count": 12,
            "target_images_per_request": 1,
            "images_per_request": 13,
            "source_class_sequence": [
                {"source_dataset": dataset, "class": class_name}
                for dataset, class_name in EXPECTED_DEMONSTRATION_SEQUENCE
            ],
            "class_counts_per_source_dataset": {
                "bcdata": {"low": 2, "medium": 2, "high": 2},
                "shid": {"low": 2, "medium": 2, "high": 2},
            },
            "class_cutoffs": {"low": "<16", "medium": "16<=x<30", "high": ">=30"},
            "demonstration_source": demonstration_source,
            "few_shot_manifest_sha256": few_shot_sha256,
            "demonstrations": demos_manifest,
            "system_addendum": FEW_SHOT_SYSTEM_ADDENDUM,
            "system_addendum_sha256": sha256_bytes(
                FEW_SHOT_SYSTEM_ADDENDUM.encode("utf-8")
            ),
        },
        "targets": {
            "input": str(target_input.expanduser().resolve()),
            "count": len(targets),
            "manifest": targets_manifest,
            "manifest_sha256": canonical_sha256(targets_manifest),
            "leakage_check": leakage,
        },
        "model": {
            "name": args.model,
            "artifacts": artifacts,
        },
        "generation": {
            "temperature": args.temperature,
            "seed": None if args.omit_seed else args.seed,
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
        "execution": {
            "base_url": base_url,
            "physical_gpu": args.physical_gpu,
            "context_length": args.context_length,
            "gpu_offload": args.gpu_offload,
            "internal_image_max_dimension_pixels": args.image_max_dimension,
            "lmstudio_version": args.lmstudio_version,
            "runtime": args.runtime,
            "settings": settings_observation,
        },
        "software": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "requests": package_version("requests"),
        },
        "artifacts_sha256": {
            "evaluation_lmstudio_few_shot.py": sha256_file(Path(__file__).resolve()),
            "prediction_parser.py": sha256_file(THIS_DIR / "prediction_parser.py"),
        },
    }
    if output_dir.exists() and any(output_dir.iterdir()) and not (
        output_dir / "run_config.json"
    ).is_file():
        raise RuntimeError(
            f"Refusing a non-empty output without run_config.json: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config, fingerprint = prepare_run_config(
        output_dir / "run_config.json", identity, server_observation
    )
    (output_dir / "responses").mkdir(exist_ok=True)
    (output_dir / "failures").mkdir(exist_ok=True)
    write_json_atomic(
        output_dir / "few_shot_manifest.json",
        {
            "schema_version": 1,
            "dataset_key": args.dataset_key,
            "source": demonstration_source,
            "demonstration_count": len(demonstrations),
            "source_class_sequence": [
                {
                    "source_dataset": item["source_dataset"],
                    "class": item["class"],
                }
                for item in demonstrations
            ],
            "manifest_sha256": few_shot_sha256,
            "demonstrations": demos_manifest,
        },
    )
    write_json_atomic(output_dir / "targets_manifest.json", targets_manifest)
    write_json_atomic(
        output_dir / "message_structure.json",
        message_structure_manifest(demonstrations, system_path, user_path),
    )
    validation_report = {
        "validated_at_utc": utc_now(),
        "status": "valid",
        "dataset_key": args.dataset_key,
        "demonstration_count": len(demonstrations),
        "source_class_sequence": [
            {
                "source_dataset": item["source_dataset"],
                "class": item["class"],
            }
            for item in demonstrations
        ],
        "few_shot_manifest_sha256": few_shot_sha256,
        "target_count": len(targets),
        "labeled_target_count": sum(
            item["annotation"] is not None for item in targets_manifest
        ),
        "leakage_check": leakage,
        "context_length": args.context_length,
        "images_per_request": 13,
        "server_checked": not args.validate_only,
    }
    write_json_atomic(output_dir / "validation_report.json", validation_report)
    if args.validate_only:
        run_config["status"] = "validated_only"
        run_config["last_finished_at_utc"] = utc_now()
        write_json_atomic(output_dir / "run_config.json", run_config)
        print(json.dumps(validation_report, indent=2, ensure_ascii=False))
        print(f"--- Validation output: {output_dir} ---", flush=True)
        return output_dir

    records = write_aggregate_outputs(output_dir, targets, fingerprint)
    completed_paths = {
        data["evaluation_metadata"]["image_path"] for data in records
    }
    pending = [target for target in targets if str(target) not in completed_paths]
    failures: list[str] = []
    print(f"--- LM Studio endpoint: {base_url} ---", flush=True)
    print(f"--- Model: {args.model} ---", flush=True)
    print(
        "--- Twelve-shot: each source dataset contributes low=2, "
        f"medium=2, high=2; targets={len(targets)} ---",
        flush=True,
    )
    print(
        f"--- Configuration: context={args.context_length}, "
        f"temperature={args.temperature}, "
        f"seed={'omitted' if args.omit_seed else args.seed}, "
        f"instruction_set={args.prompt_set}, offload={args.gpu_offload} ---",
        flush=True,
    )
    for ordinal, target in enumerate(pending, 1):
        try:
            data = run_target(
                session=session,
                base_url=base_url,
                target=target,
                demonstrations=demonstrations,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                args=args,
                run_fingerprint=fingerprint,
                few_shot_sha256=few_shot_sha256,
                response_path=output_dir / "responses" / f"{target.stem}.json",
                failure_path=output_dir / "failures" / f"{target.stem}.json",
            )
            records = write_aggregate_outputs(output_dir, targets, fingerprint)
            evaluation = data["evaluation_metadata"]
            print(
                f"[OK] {ordinal}/{len(pending)} {target.name} -> "
                f"Pred: {float(evaluation['prediction']['index_percent']):.2f}% "
                f"(Time: {float(evaluation['elapsed_seconds']):.2f}s)",
                flush=True,
            )
        except Exception as exc:
            failures.append(target.name)
            print(f"[ERROR] {target.name}: {exc}", flush=True)
        if args.pause:
            time.sleep(args.pause)

    records = write_aggregate_outputs(output_dir, targets, fingerprint)
    metrics = calculate_metrics(records)
    write_json_atomic(output_dir / "metrics.json", metrics)
    write_plot(output_dir, records)
    completed_paths = {
        data["evaluation_metadata"]["image_path"] for data in records
    }
    missing = [target.name for target in targets if str(target) not in completed_paths]
    run_config["last_finished_at_utc"] = utc_now()
    run_config["result"] = {
        "expected_images": len(targets),
        "completed_images": len(records),
        "failures_this_invocation": failures,
        "missing_images": missing,
        "metrics_path": str(output_dir / "metrics.json"),
    }
    run_config["status"] = "complete" if not missing else "incomplete"
    write_json_atomic(output_dir / "run_config.json", run_config)
    print(f"--- Output: {output_dir} ---", flush=True)
    if missing:
        raise RuntimeError(
            f"Evaluation incomplete: {len(missing)} of {len(targets)} targets remain"
        )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Ki-67 with Qwen3-VL 32B using twelve balanced "
            "expert-labeled image demonstrations and one target image per request."
        )
    )
    parser.add_argument("dataset_key", choices=("bcdata", "shid"))
    parser.add_argument("target", help="Target image path or directory")
    parser.add_argument("--output-dir")
    parser.add_argument("--demonstrations-json")
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="Process one named image from a target directory; repeat as needed.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--require-subject-disjoint", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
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
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--omit-seed", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--image-max-dimension", type=int, default=DEFAULT_IMAGE_MAX_DIMENSION)
    parser.add_argument("--gpu-offload", default="0.20")
    parser.add_argument(
        "--physical-gpu", default=os.environ.get("BENCHMARK_GPU_PHYSICAL")
    )
    parser.add_argument("--lmstudio-version", default="0.3.37+1")
    parser.add_argument(
        "--runtime",
        default="llama.cpp-linux-x86_64-nvidia-cuda-avx2@1.101.0",
    )
    parser.add_argument("--lms-command", default=str(DEFAULT_LMS_COMMAND))
    parser.add_argument("--lmstudio-settings", default=str(DEFAULT_LMSTUDIO_SETTINGS))
    parser.add_argument("--model-file", default=str(DEFAULT_MODEL_FILE))
    parser.add_argument("--projector-file", default=str(DEFAULT_PROJECTOR_FILE))
    parser.add_argument("--expected-model-sha256", default=DEFAULT_MODEL_SHA256)
    parser.add_argument(
        "--expected-projector-sha256", default=DEFAULT_PROJECTOR_SHA256
    )
    parser.add_argument("--skip-artifact-verification", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    fatal_error_path: Path | None = None
    try:
        arguments = parse_args()
        if arguments.output_dir:
            output_candidate = Path(arguments.output_dir).expanduser().resolve()
            if output_candidate.is_relative_to(REPO_ROOT):
                fatal_error_path = output_candidate / "FATAL_ERROR_LOG.txt"
        main(arguments)
    except Exception:
        error_message = traceback.format_exc()
        print(f"\nCRITICAL FAILURE:\n{error_message}", flush=True)
        if fatal_error_path is not None:
            fatal_error_path.parent.mkdir(parents=True, exist_ok=True)
            fatal_error_path.write_text(error_message, encoding="utf-8")
        sys.exit(1)
