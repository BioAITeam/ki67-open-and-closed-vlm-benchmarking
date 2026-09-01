from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

from scipy.stats import binomtest, wilcoxon


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_ROOT = REPO_ROOT / "5.results/qwen3vl_32b"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "5.results/qwen3vl_32b_few_shot"
EXPECTED = {"bcdata": 402, "shid": 700}
METRIC_KEYS = (
    "r2",
    "mse",
    "rmse",
    "mae",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "mean_latency_sec",
    "mean_prompt_tokens",
    "mean_completion_tokens",
)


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
    precision_values: list[float] = []
    recall_values: list[float] = []
    f1_values: list[float] = []
    for index in range(3):
        true_positive = confusion[index][index]
        predicted_count = sum(confusion[row][index] for row in range(3))
        support = sum(confusion[index])
        precision = safe_div(true_positive, predicted_count)
        recall = safe_div(true_positive, support)
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(safe_div(2 * precision * recall, precision + recall))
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
        "macro_precision": statistics.fmean(precision_values),
        "macro_recall": statistics.fmean(recall_values),
        "macro_f1": statistics.fmean(f1_values),
        "mean_latency_sec": statistics.fmean(latencies) if latencies else None,
        "mean_prompt_tokens": (
            statistics.fmean(prompt_tokens) if prompt_tokens else None
        ),
        "mean_completion_tokens": (
            statistics.fmean(completion_tokens) if completion_tokens else None
        ),
        "retry_count": (
            int(sum(max(0.0, value - 1.0) for value in attempts))
            if attempts
            else None
        ),
        "confusion_matrix": confusion,
    }


def paired_tests(
    benchmark: dict[str, dict[str, Any]],
    twelve_shot: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    names = sorted(benchmark)
    error_differences = [
        abs(twelve_shot[name]["predicted"] - benchmark[name]["true"])
        - abs(benchmark[name]["predicted"] - benchmark[name]["true"])
        for name in names
    ]
    wilcoxon_p = 1.0
    if not all(value == 0 for value in error_differences):
        wilcoxon_p = float(
            wilcoxon(
                error_differences, zero_method="pratt", alternative="two-sided"
            ).pvalue
        )
    benchmark_correct = [
        ki67_class(benchmark[name]["predicted"])
        == ki67_class(benchmark[name]["true"])
        for name in names
    ]
    twelve_correct = [
        ki67_class(twelve_shot[name]["predicted"])
        == ki67_class(twelve_shot[name]["true"])
        for name in names
    ]
    benchmark_only = sum(
        a and not b for a, b in zip(benchmark_correct, twelve_correct)
    )
    twelve_only = sum(b and not a for a, b in zip(benchmark_correct, twelve_correct))
    discordant = benchmark_only + twelve_only
    mcnemar_p = 1.0
    if discordant:
        mcnemar_p = float(
            binomtest(min(benchmark_only, twelve_only), discordant, 0.5).pvalue
        )
    return {
        "wilcoxon_absolute_error_p": wilcoxon_p,
        "mcnemar_benchmark_only_correct": benchmark_only,
        "mcnemar_twelve_shot_only_correct": twelve_only,
        "mcnemar_exact_p": mcnemar_p,
    }


def validate_records(
    dataset: str,
    conditions: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    expected = EXPECTED[dataset]
    for condition, records in conditions.items():
        if len(records) != expected:
            raise RuntimeError(
                f"{dataset}/{condition} has {len(records)} records; "
                f"expected {expected}"
            )
    names = sorted(conditions["primary_benchmark"])
    image_set = set(names)
    for condition, records in conditions.items():
        if set(records) != image_set:
            raise RuntimeError(f"Image-set mismatch for {dataset}/{condition}")
        for image in names:
            if (
                records[image]["true"]
                != conditions["primary_benchmark"][image]["true"]
            ):
                raise RuntimeError(
                    f"Ground-truth mismatch for {dataset}/{condition}/{image}"
                )
    return names


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_dataset(
    dataset: str,
    benchmark_root: Path,
    twelve_shot_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    conditions = {
        "primary_benchmark": read_results(
            benchmark_root / dataset / "ki67_results.csv"
        ),
        "twelve_shot": read_results(
            twelve_shot_root / dataset / "ki67_results.csv"
        ),
    }
    names = validate_records(dataset, conditions)
    condition_metrics = {
        condition: metrics(records) for condition, records in conditions.items()
    }
    benchmark_metrics = condition_metrics["primary_benchmark"]
    twelve_metrics = condition_metrics["twelve_shot"]
    deltas = {
        key: None
        if benchmark_metrics[key] is None or twelve_metrics[key] is None
        else twelve_metrics[key] - benchmark_metrics[key]
        for key in METRIC_KEYS
    }
    per_image_rows = []
    for image in names:
        truth = conditions["primary_benchmark"][image]["true"]
        benchmark_prediction = conditions["primary_benchmark"][image]["predicted"]
        twelve_prediction = conditions["twelve_shot"][image]["predicted"]
        per_image_rows.append(
            {
                "dataset": dataset,
                "image": image,
                "true": truth,
                "primary_benchmark": benchmark_prediction,
                "twelve_shot": twelve_prediction,
                "benchmark_absolute_error": abs(benchmark_prediction - truth),
                "twelve_shot_absolute_error": abs(twelve_prediction - truth),
                "absolute_error_change_twelve_shot_minus_benchmark": (
                    abs(twelve_prediction - truth) - abs(benchmark_prediction - truth)
                ),
                "true_class": ki67_class(truth),
                "benchmark_class": ki67_class(benchmark_prediction),
                "twelve_shot_class": ki67_class(twelve_prediction),
            }
        )
    write_csv(
        output_dir / f"per_image_comparison_{dataset}.csv", per_image_rows
    )
    return {
        "dataset": dataset,
        "conditions": condition_metrics,
        "delta_twelve_shot_minus_primary_benchmark": deltas,
        "paired_tests": paired_tests(
            conditions["primary_benchmark"], conditions["twelve_shot"]
        ),
        "prediction_agreement": {
            "primary_benchmark_vs_twelve_shot": sum(
                conditions["primary_benchmark"][name]["predicted"]
                == conditions["twelve_shot"][name]["predicted"]
                for name in names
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
        description=(
            "Compare Qwen3-VL 32B twelve-shot results with the primary benchmark."
        )
    )
    parser.add_argument(
        "--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark_root = args.benchmark_root.resolve()
    results_root = args.results_root.resolve()
    output_dir = (args.output_dir or results_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        dataset: analyze_dataset(
            dataset,
            benchmark_root,
            results_root,
            output_dir,
        )
        for dataset in ("bcdata", "shid")
    }
    metric_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for dataset in ("bcdata", "shid"):
        for condition, values in results[dataset]["conditions"].items():
            metric_rows.append(
                serialize_metric_row(
                    {"dataset": dataset, "condition": condition, **values}
                )
            )
        paired_rows.append(
            {
                "dataset": dataset,
                **results[dataset]["delta_twelve_shot_minus_primary_benchmark"],
                **results[dataset]["paired_tests"],
                **results[dataset]["prediction_agreement"],
            }
        )
    write_csv(output_dir / "metrics_comparison.csv", metric_rows)
    write_csv(output_dir / "paired_comparisons.csv", paired_rows)
    (output_dir / "analysis.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(output_dir)


if __name__ == "__main__":
    main()
