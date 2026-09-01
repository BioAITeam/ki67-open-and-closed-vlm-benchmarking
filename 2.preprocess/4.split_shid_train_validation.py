from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = (
    REPO_ROOT
    / "1.data_access/data_full_SHIDC-B-Ki-67/1.bare_images/Train_full"
)
DEFAULT_TRAIN = DEFAULT_SOURCE.parent / "Train"
DEFAULT_VALIDATION = DEFAULT_SOURCE.parent / "Validation"
DEFAULT_SEED = 64
DEFAULT_VALIDATION_FRACTION = 0.2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def collect_pairs(source: Path) -> dict[str, dict[str, Path]]:
    images = {path.stem: path for path in source.glob("*.jpg") if path.is_file()}
    annotations = {
        path.stem: path for path in source.glob("*.json") if path.is_file()
    }
    missing_annotations = sorted(set(images) - set(annotations))
    missing_images = sorted(set(annotations) - set(images))
    if missing_annotations or missing_images:
        raise RuntimeError(
            "Unpaired files in Train_full. "
            f"Missing JSON: {missing_annotations[:10]}. "
            f"Missing JPG: {missing_images[:10]}."
        )
    if not images:
        raise RuntimeError(f"No JPG/JSON pairs found in {source}")
    return {
        stem: {"image": images[stem], "annotation": annotations[stem]}
        for stem in sorted(images)
    }


def split_stems(
    stems: list[str], seed: int, validation_fraction: float
) -> tuple[list[str], list[str]]:
    shuffled = list(stems)
    random.Random(seed).shuffle(shuffled)
    validation_count = math.floor(len(shuffled) * validation_fraction)
    if validation_count <= 0 or validation_count >= len(shuffled):
        raise ValueError(
            "The validation fraction must produce non-empty Train and Validation sets"
        )
    validation = shuffled[:validation_count]
    train = shuffled[validation_count:]
    return train, validation


def ensure_destinations_absent(destinations: list[Path]) -> None:
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Destination paths must not exist before splitting: " + ", ".join(existing)
        )


def copy_partition(
    stems: list[str], pairs: dict[str, dict[str, Path]], destination: Path
) -> None:
    destination.mkdir(parents=True)
    for stem in stems:
        shutil.copy2(pairs[stem]["image"], destination / f"{stem}.jpg")
        shutil.copy2(pairs[stem]["annotation"], destination / f"{stem}.json")


def build_records(
    pairs: dict[str, dict[str, Path]],
    train: list[str],
    validation: list[str],
) -> list[dict[str, Any]]:
    assignment = {stem: "Train" for stem in train}
    assignment.update({stem: "Validation" for stem in validation})
    order = {
        ("Train", stem): index for index, stem in enumerate(train, start=1)
    }
    order.update(
        {
            ("Validation", stem): index
            for index, stem in enumerate(validation, start=1)
        }
    )
    records = []
    for stem in sorted(pairs):
        split = assignment[stem]
        image = pairs[stem]["image"]
        annotation = pairs[stem]["annotation"]
        records.append(
            {
                "stem": stem,
                "split": split,
                "shuffle_position_within_split": order[(split, stem)],
                "image_name": image.name,
                "annotation_name": annotation.name,
                "image_size_bytes": image.stat().st_size,
                "annotation_size_bytes": annotation.stat().st_size,
                "image_sha256": sha256_file(image),
                "annotation_sha256": sha256_file(annotation),
            }
        )
    return records


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    fields = list(records[0])
    with temporary.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a reproducible SHIDC-B-Ki-67 Train/Validation split from "
            "paired JPG and JSON files in Train_full."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--train-output", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument(
        "--validation-output", type=Path, default=DEFAULT_VALIDATION
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION
    )
    parser.add_argument("--manifest-prefix", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    train_output = args.train_output.expanduser().resolve()
    validation_output = args.validation_output.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Train_full not found: {source}")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if train_output == validation_output:
        raise ValueError("Train and Validation outputs must be different")
    if source in {train_output, validation_output}:
        raise ValueError("Train_full cannot also be an output directory")

    pairs = collect_pairs(source)
    train, validation = split_stems(
        list(pairs), args.seed, args.validation_fraction
    )
    records = build_records(pairs, train, validation)
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "algorithm": (
            "Sort stems lexicographically, shuffle with random.Random(seed), "
            "assign the first floor(N * validation_fraction) stems to Validation, "
            "and assign the remainder to Train."
        ),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "source": str(source),
        "train_output": str(train_output),
        "validation_output": str(validation_output),
        "total_pairs": len(pairs),
        "train_pairs": len(train),
        "validation_pairs": len(validation),
        "overlap_count": len(set(train) & set(validation)),
        "coverage_complete": set(train) | set(validation) == set(pairs),
        "records_sha256": canonical_sha256(records),
        "records": records,
    }
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "records"},
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.dry_run:
        return

    ensure_destinations_absent([train_output, validation_output])
    train_staging = train_output.with_name(f".{train_output.name}.tmp-{os.getpid()}")
    validation_staging = validation_output.with_name(
        f".{validation_output.name}.tmp-{os.getpid()}"
    )
    ensure_destinations_absent([train_staging, validation_staging])
    try:
        copy_partition(train, pairs, train_staging)
        copy_partition(validation, pairs, validation_staging)
        train_staging.replace(train_output)
        validation_staging.replace(validation_output)
    except Exception:
        shutil.rmtree(train_staging, ignore_errors=True)
        shutil.rmtree(validation_staging, ignore_errors=True)
        raise

    prefix = args.manifest_prefix or f"train_validation_split_seed{args.seed}"
    manifest_root = source.parent
    write_json_atomic(manifest_root / f"{prefix}.json", summary)
    write_csv_atomic(manifest_root / f"{prefix}.csv", records)
    print(f"Manifest JSON: {manifest_root / f'{prefix}.json'}")
    print(f"Manifest CSV: {manifest_root / f'{prefix}.csv'}")


if __name__ == "__main__":
    main()
