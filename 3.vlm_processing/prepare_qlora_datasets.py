from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def natural_key(path: Path) -> tuple[Any, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    )


def stratum_for(value: float) -> str:
    if value < 16.0:
        return "low"
    if value < 30.0:
        return "medium"
    return "high"


def target_response(positive: int, negative: int) -> str:
    total = positive + negative
    ratio = positive / total if total else 0.0
    percentage = ratio * 100.0
    return "\n".join(
        [
            f"Positive cells: {positive}",
            f"Negative cells: {negative}",
            f"Proliferation Index = ({positive})/({positive}+{negative})",
            f"Proliferation Index = ({positive})/({total})",
            f"Proliferation Index = {ratio:.6f}",
            f"Proliferation Index = {ratio:.6f} * 100",
            f"Proliferation Index: {percentage:.2f}%",
        ]
    )


def paired_paths(directory: Path) -> list[tuple[Path, Path]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {directory}")
    annotations = {path.stem: path for path in directory.glob("*.json")}
    images = {path.stem: path for path in directory.glob("*.jpg")}
    if annotations.keys() != images.keys():
        missing_images = sorted(annotations.keys() - images.keys())
        missing_annotations = sorted(images.keys() - annotations.keys())
        raise ValueError(
            f"Unpaired files in {directory}: missing_images={missing_images[:10]}, "
            f"missing_annotations={missing_annotations[:10]}"
        )
    return [
        (images[stem], annotations[stem])
        for stem in sorted(images, key=lambda value: natural_key(Path(value)))
    ]


def annotation_counts(path: Path) -> tuple[int, int]:
    annotations = load_json(path)
    if not isinstance(annotations, list):
        raise ValueError(f"Annotation must contain a list: {path}")
    labels = [item.get("label_id") for item in annotations]
    unexpected = sorted({label for label in labels if label not in {1, 2}})
    if unexpected:
        raise ValueError(f"Unexpected labels {unexpected} in {path}")
    return labels.count(1), labels.count(2)


def build_sample(
    dataset_key: str,
    dataset_name: str,
    split: str,
    image_path: Path,
    annotation_path: Path,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    positive, negative = annotation_counts(annotation_path)
    total = positive + negative
    ki67 = 100.0 * positive / total if total else 0.0
    return {
        "sample_id": f"{dataset_key}:{split}:{image_path.stem}",
        "dataset": dataset_key,
        "dataset_name": dataset_name,
        "split": split,
        "source_stem": image_path.stem,
        "image": str(image_path.resolve()),
        "annotation": str(annotation_path.resolve()),
        "image_sha256": sha256(image_path),
        "annotation_sha256": sha256(annotation_path),
        "positive_cells": positive,
        "negative_cells": negative,
        "total_cells": total,
        "ki67_index": round(ki67, 8),
        "stratum": stratum_for(ki67),
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path.resolve())},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": target_response(positive, negative)}
                ],
            },
        ],
    }


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset = Counter(sample["dataset"] for sample in samples)
    by_stratum = Counter(sample["stratum"] for sample in samples)
    zero_cell_samples = sum(sample["total_cells"] == 0 for sample in samples)
    return {
        "samples": len(samples),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_stratum": dict(sorted(by_stratum.items())),
        "zero_cell_samples": zero_cell_samples,
        "positive_cells": sum(sample["positive_cells"] for sample in samples),
        "negative_cells": sum(sample["negative_cells"] for sample in samples),
    }


def image_hashes(directory: Path) -> dict[str, list[str]]:
    hashes: dict[str, list[str]] = {}
    for path in sorted(directory.glob("*.jpg"), key=natural_key):
        hashes.setdefault(sha256(path), []).append(str(path.resolve()))
    return hashes


def overlap_details(
    left: dict[str, list[str]], right: dict[str, list[str]]
) -> list[dict[str, Any]]:
    return [
        {"sha256": digest, "left": left[digest], "right": right[digest]}
        for digest in sorted(left.keys() & right.keys())
    ]


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_json(config_path)
    system_prompt_path = Path(config["system_prompt"])
    user_prompt_path = Path(config["user_prompt"])
    system_prompt = system_prompt_path.read_text(encoding="utf-8").strip()
    user_prompt = user_prompt_path.read_text(encoding="utf-8").strip()
    train_samples: list[dict[str, Any]] = []
    validation_samples: list[dict[str, Any]] = []
    integrity: dict[str, Any] = {}

    for dataset_key, dataset in config["datasets"].items():
        dataset_name = dataset["display_name"]
        train_dir = Path(dataset["train_dir"])
        validation_dir = Path(dataset["validation_dir"])
        test_dir = Path(dataset["test_dir"])
        train_pairs = paired_paths(train_dir)
        validation_pairs = paired_paths(validation_dir)
        test_pairs = paired_paths(test_dir)
        observed = {
            "train": len(train_pairs),
            "validation": len(validation_pairs),
            "test": len(test_pairs),
        }
        expected = {
            "train": int(dataset["expected_train"]),
            "validation": int(dataset["expected_validation"]),
            "test": int(dataset["expected_test"]),
        }
        if observed != expected:
            raise ValueError(
                f"Unexpected counts for {dataset_name}: observed={observed}, expected={expected}"
            )

        dataset_train = [
            build_sample(
                dataset_key,
                dataset_name,
                "train",
                image_path,
                annotation_path,
                system_prompt,
                user_prompt,
            )
            for image_path, annotation_path in train_pairs
        ]
        dataset_validation = [
            build_sample(
                dataset_key,
                dataset_name,
                "validation",
                image_path,
                annotation_path,
                system_prompt,
                user_prompt,
            )
            for image_path, annotation_path in validation_pairs
        ]
        train_samples.extend(dataset_train)
        validation_samples.extend(dataset_validation)

        train_hashes = {
            sample["image_sha256"]: [sample["image"]] for sample in dataset_train
        }
        validation_hashes = {
            sample["image_sha256"]: [sample["image"]]
            for sample in dataset_validation
        }
        test_hashes = image_hashes(test_dir)
        overlaps = {
            "train_validation": overlap_details(train_hashes, validation_hashes),
            "train_test": overlap_details(train_hashes, test_hashes),
            "validation_test": overlap_details(validation_hashes, test_hashes),
        }
        if any(overlaps.values()):
            raise ValueError(f"Cross-split image duplication detected for {dataset_name}")
        integrity[dataset_key] = {
            "display_name": dataset_name,
            "observed_counts": observed,
            "expected_counts": expected,
            "overlaps": {name: len(value) for name, value in overlaps.items()},
        }

    rng_train = random.Random(int(config["seed"]))
    rng_validation = random.Random(int(config["seed"]) + 1)
    rng_train.shuffle(train_samples)
    rng_validation.shuffle(validation_samples)
    for index, sample in enumerate(train_samples):
        sample["manifest_index"] = index
    for index, sample in enumerate(validation_samples):
        sample["manifest_index"] = index

    expected_counts = config["expected_counts"]
    if len(train_samples) != int(expected_counts["train"]):
        raise ValueError(f"Unexpected combined training count: {len(train_samples)}")
    if len(validation_samples) != int(expected_counts["validation"]):
        raise ValueError(f"Unexpected combined validation count: {len(validation_samples)}")

    created_utc = utc_now()
    common_metadata = {
        "schema_version": config["schema_version"],
        "experiment_name": config["experiment_name"],
        "purpose": config["purpose"],
        "created_utc": created_utc,
        "seed": config["seed"],
        "system_prompt": str(system_prompt_path.resolve()),
        "system_prompt_sha256": sha256(system_prompt_path),
        "user_prompt": str(user_prompt_path.resolve()),
        "user_prompt_sha256": sha256(user_prompt_path),
        "target_definition": "Ki-67 = positive cells / (positive cells + negative cells) x 100",
        "target_supervision": "assistant response tokens only",
        "strata": {"low": "<16%", "medium": "16% to <30%", "high": ">=30%"},
    }
    train_manifest = {
        "metadata": {**common_metadata, "split": "train", **summarize(train_samples)},
        "samples": train_samples,
    }
    validation_manifest = {
        "metadata": {
            **common_metadata,
            "split": "validation",
            **summarize(validation_samples),
        },
        "samples": validation_samples,
    }
    train_manifest_path = Path(config["manifests"]["train"])
    validation_manifest_path = Path(config["manifests"]["validation"])
    write_json(train_manifest_path, train_manifest)
    write_json(validation_manifest_path, validation_manifest)

    experiment_root = Path(config["experiment_root"])
    config_snapshot_dir = experiment_root / "config"
    shutil.copy2(
        system_prompt_path,
        config_snapshot_dir / "system_instruction1_snapshot.txt",
    )
    shutil.copy2(
        user_prompt_path,
        config_snapshot_dir / "user_instruction1_snapshot.txt",
    )
    inventory = {
        "created_utc": created_utc,
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "train_manifest": str(train_manifest_path),
        "train_manifest_sha256": sha256(train_manifest_path),
        "validation_manifest": str(validation_manifest_path),
        "validation_manifest_sha256": sha256(validation_manifest_path),
        "train": summarize(train_samples),
        "validation": summarize(validation_samples),
        "split_integrity": integrity,
        "test_images_used_for_training": 0,
        "test_images_used_for_validation": 0,
    }
    inventory_path = Path(config["inventory_dir"]) / "dataset_inventory.json"
    write_json(inventory_path, inventory)

    report_lines = [
        "# Dataset Preparation Report",
        "",
        f"- Seed: `{config['seed']}`",
        f"- Training samples: `{len(train_samples)}`",
        f"- Validation samples: `{len(validation_samples)}`",
        "- Test images used for training or validation: `0`",
        "- Cross-split SHA-256 overlaps: `0`",
        "",
        "| Dataset | Train | Validation | Test reserved |",
        "|---|---:|---:|---:|",
    ]
    for dataset in integrity.values():
        counts = dataset["observed_counts"]
        report_lines.append(
            f"| {dataset['display_name']} | {counts['train']} | "
            f"{counts['validation']} | {counts['test']} |"
        )
    report_lines.extend(
        [
            "",
            "The manifests contain the image path, annotation path, cell counts, Ki-67 target,",
            "clinical instruction messages, target assistant response, source split, and SHA-256 hashes for",
            "every supervised sample. Training order uses seed 64. Validation order uses seed 65.",
        ]
    )
    report_path = Path(config["report_dir"]) / "DATASET_PREPARATION_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
