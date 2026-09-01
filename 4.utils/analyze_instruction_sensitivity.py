from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from itertools import combinations
from pathlib import Path
from typing import Any

from scipy.stats import binomtest, wilcoxon


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_ROOT = REPO_ROOT / "5.results/qwen3vl_32b"
DEFAULT_VARIANTS_ROOT = REPO_ROOT / "5.results/qwen3vl_32b_prompt_sensitivity"
EXPECTED = {"bcdata": 402, "shid": 700}


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records: dict[str, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        required = {"image", "predicted", "true"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path}: {reader.fieldnames}")
        for row in reader:
            image = row["image"].strip()
            if image in records:
                raise ValueError(f"Duplicate image in {path}: {image}")
            records[image] = {
                **row,
                "predicted": float(row["predicted"]),
                "true": float(row["true"]),
            }
    return records


def ki67_class(value: float) -> int:
    if value < 16.0:
        return 0
    if value < 30.0:
        return 1
    return 2


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def optional_values(rows: list[dict[str, Any]], field: str) -> list[float]:
    return [
        float(row[field])
        for row in rows
        if row.get(field) not in {None, ""}
    ]


def metrics(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(records.values())
    truths = [float(row["true"]) for row in rows]
    predictions = [float(row["predicted"]) for row in rows]
    errors = [prediction - truth for truth, prediction in zip(truths, predictions)]
    mse = statistics.fmean(error * error for error in errors)
    mean_truth = statistics.fmean(truths)
    sst = sum((truth - mean_truth) ** 2 for truth in truths)
    sse = sum(error * error for error in errors)
    confusion = [[0, 0, 0] for _ in range(3)]
    for truth, prediction in zip(truths, predictions):
        confusion[ki67_class(truth)][ki67_class(prediction)] += 1
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    for index in range(3):
        true_positive = confusion[index][index]
        predicted_count = sum(confusion[row][index] for row in range(3))
        support = sum(confusion[index])
        precision = safe_div(true_positive, predicted_count)
        recall = safe_div(true_positive, support)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(safe_div(2 * precision * recall, precision + recall))
    latencies = optional_values(rows, "response_time_sec")
    prompt_tokens = optional_values(rows, "prompt_tokens")
    completion_tokens = optional_values(rows, "completion_tokens")
    attempts = optional_values(rows, "attempt_count")
    return {
        "n": len(rows),
        "r2": None if sst == 0 else 1.0 - sse / sst,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": statistics.fmean(abs(error) for error in errors),
        "accuracy": sum(confusion[index][index] for index in range(3)) / len(rows),
        "macro_precision": statistics.fmean(precisions),
        "macro_recall": statistics.fmean(recalls),
        "macro_f1": statistics.fmean(f1_scores),
        "mean_latency_sec": statistics.fmean(latencies) if latencies else None,
        "mean_prompt_tokens": (
            statistics.fmean(prompt_tokens) if prompt_tokens else None
        ),
        "mean_completion_tokens": (
            statistics.fmean(completion_tokens) if completion_tokens else None
        ),
        "total_attempts": int(sum(attempts)) if attempts else None,
        "retry_count": (
            int(sum(max(0.0, value - 1.0) for value in attempts))
            if attempts
            else None
        ),
        "confusion_matrix": confusion,
    }


def wilcoxon_pvalue(values: list[float]) -> float:
    if not values or all(value == 0 for value in values):
        return 1.0
    return float(
        wilcoxon(values, zero_method="pratt", alternative="two-sided").pvalue
    )


def mcnemar_exact_pvalue(
    first_correct: list[bool], second_correct: list[bool]
) -> tuple[int, int, float]:
    first_only = sum(a and not b for a, b in zip(first_correct, second_correct))
    second_only = sum(b and not a for a, b in zip(first_correct, second_correct))
    discordant = first_only + second_only
    pvalue = 1.0
    if discordant:
        pvalue = float(
            binomtest(min(first_only, second_only), discordant, 0.5).pvalue
        )
    return first_only, second_only, pvalue


def holm_adjust(rows: list[dict[str, Any]], key: str, output_key: str) -> None:
    ordered = sorted(enumerate(rows), key=lambda pair: float(pair[1][key]))
    adjusted = [1.0] * len(rows)
    running = 0.0
    for rank, (original_index, row) in enumerate(ordered):
        value = min(1.0, (len(rows) - rank) * float(row[key]))
        running = max(running, value)
        adjusted[original_index] = running
    for row, value in zip(rows, adjusted):
        row[output_key] = value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_inputs(
    dataset: str,
    instruction_records: dict[int, dict[str, dict[str, Any]]],
) -> list[str]:
    expected = EXPECTED[dataset]
    names = sorted(instruction_records[1])
    image_set = set(names)
    for instruction_set, records in instruction_records.items():
        if len(records) != expected:
            raise RuntimeError(
                f"{dataset}/clinical instruction {instruction_set} has "
                f"{len(records)} records; "
                f"expected {expected}"
            )
        if set(records) != image_set:
            raise RuntimeError(
                f"Image-set mismatch for {dataset}/clinical instruction "
                f"{instruction_set}"
            )
        for image in names:
            if records[image]["true"] != instruction_records[1][image]["true"]:
                raise RuntimeError(f"Ground-truth mismatch: {dataset}/{image}")
    return names


def instruction_results_path(
    variants_root: Path, instruction_set: int, dataset: str
) -> Path:
    candidates = (
        variants_root / f"instruction_{instruction_set}" / dataset,
        variants_root / f"prompt_{instruction_set}" / dataset,
    )
    for directory in candidates:
        path = directory / "ki67_results.csv"
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Clinical instruction results not found in: "
        + ", ".join(str(directory) for directory in candidates)
    )


def analyze_dataset(
    dataset: str,
    benchmark_root: Path,
    variants_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    instruction_records = {
        1: read_results(benchmark_root / dataset / "ki67_results.csv"),
        2: read_results(instruction_results_path(variants_root, 2, dataset)),
        3: read_results(instruction_results_path(variants_root, 3, dataset)),
    }
    names = validate_inputs(dataset, instruction_records)
    metric_payload: dict[str, Any] = {}
    metric_rows: list[dict[str, Any]] = []
    for instruction_set in (1, 2, 3):
        values = metrics(instruction_records[instruction_set])
        metric_payload[f"instruction_{instruction_set}"] = values
        metric_rows.append(
            {
                "dataset": dataset,
                "condition": (
                    "instruction_1_benchmark"
                    if instruction_set == 1
                    else f"instruction_{instruction_set}"
                ),
                **values,
            }
        )

    per_image_rows: list[dict[str, Any]] = []
    for image in names:
        predictions = [
            instruction_records[key][image]["predicted"] for key in (1, 2, 3)
        ]
        truth = instruction_records[1][image]["true"]
        per_image_rows.append(
            {
                "dataset": dataset,
                "image": image,
                "true": truth,
                "instruction_1_benchmark": predictions[0],
                "instruction_2": predictions[1],
                "instruction_3": predictions[2],
                "instruction_mean": statistics.fmean(predictions),
                "instruction_std_population": statistics.pstdev(predictions),
                "instruction_range": max(predictions) - min(predictions),
                "all_three_predictions_equal": len(set(predictions)) == 1,
                "all_three_classes_equal": (
                    len({ki67_class(value) for value in predictions}) == 1
                ),
            }
        )

    pairwise_rows: list[dict[str, Any]] = []
    for first, second in combinations((1, 2, 3), 2):
        first_predictions = [
            instruction_records[first][name]["predicted"] for name in names
        ]
        second_predictions = [
            instruction_records[second][name]["predicted"] for name in names
        ]
        truths = [instruction_records[1][name]["true"] for name in names]
        differences = [a - b for a, b in zip(first_predictions, second_predictions)]
        error_differences = [
            abs(a - truth) - abs(b - truth)
            for a, b, truth in zip(first_predictions, second_predictions, truths)
        ]
        first_correct = [
            ki67_class(value) == ki67_class(truth)
            for value, truth in zip(first_predictions, truths)
        ]
        second_correct = [
            ki67_class(value) == ki67_class(truth)
            for value, truth in zip(second_predictions, truths)
        ]
        first_only, second_only, mcnemar_p = mcnemar_exact_pvalue(
            first_correct, second_correct
        )
        pairwise_rows.append(
            {
                "dataset": dataset,
                "instruction_a": first,
                "instruction_b": second,
                "exact_prediction_matches": sum(
                    a == b for a, b in zip(first_predictions, second_predictions)
                ),
                "exact_prediction_match_rate": statistics.fmean(
                    a == b for a, b in zip(first_predictions, second_predictions)
                ),
                "mean_absolute_prediction_difference": statistics.fmean(
                    abs(value) for value in differences
                ),
                "median_absolute_prediction_difference": statistics.median(
                    abs(value) for value in differences
                ),
                "mean_signed_prediction_difference_a_minus_b": statistics.fmean(
                    differences
                ),
                "wilcoxon_prediction_shift_p": wilcoxon_pvalue(differences),
                "wilcoxon_absolute_error_p": wilcoxon_pvalue(error_differences),
                "mcnemar_a_only_correct": first_only,
                "mcnemar_b_only_correct": second_only,
                "mcnemar_exact_p": mcnemar_p,
            }
        )
    holm_adjust(
        pairwise_rows,
        "wilcoxon_absolute_error_p",
        "wilcoxon_absolute_error_p_holm",
    )
    holm_adjust(pairwise_rows, "mcnemar_exact_p", "mcnemar_exact_p_holm")

    write_csv(
        output_dir / f"per_image_instruction_sensitivity_{dataset}.csv",
        per_image_rows,
    )
    return {
        "dataset": dataset,
        "metrics": metric_payload,
        "metric_rows": metric_rows,
        "pairwise_rows": pairwise_rows,
        "stability": {
            "all_three_predictions_equal_count": sum(
                bool(row["all_three_predictions_equal"]) for row in per_image_rows
            ),
            "all_three_predictions_equal_rate": statistics.fmean(
                bool(row["all_three_predictions_equal"]) for row in per_image_rows
            ),
            "all_three_classes_equal_count": sum(
                bool(row["all_three_classes_equal"]) for row in per_image_rows
            ),
            "all_three_classes_equal_rate": statistics.fmean(
                bool(row["all_three_classes_equal"]) for row in per_image_rows
            ),
            "mean_instruction_range": statistics.fmean(
                float(row["instruction_range"]) for row in per_image_rows
            ),
            "median_instruction_range": statistics.median(
                float(row["instruction_range"]) for row in per_image_rows
            ),
        },
    }


def serialize_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    serialized = dict(row)
    serialized["confusion_matrix"] = json.dumps(
        serialized["confusion_matrix"], separators=(",", ":")
    )
    return serialized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze paired Qwen3-VL 32B clinical instruction variants."
    )
    parser.add_argument(
        "--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT
    )
    parser.add_argument("--variants-root", type=Path, default=DEFAULT_VARIANTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark_root = args.benchmark_root.resolve()
    variants_root = args.variants_root.resolve()
    output_dir = (args.output_dir or variants_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        dataset: analyze_dataset(
            dataset, benchmark_root, variants_root, output_dir
        )
        for dataset in ("bcdata", "shid")
    }
    metric_rows = [
        serialize_metric_row(row)
        for dataset in ("bcdata", "shid")
        for row in results[dataset]["metric_rows"]
    ]
    pairwise_rows = [
        row
        for dataset in ("bcdata", "shid")
        for row in results[dataset]["pairwise_rows"]
    ]
    write_csv(output_dir / "metrics_summary.csv", metric_rows)
    write_csv(output_dir / "pairwise_instruction_comparisons.csv", pairwise_rows)
    (output_dir / "analysis.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(output_dir)


if __name__ == "__main__":
    main()
