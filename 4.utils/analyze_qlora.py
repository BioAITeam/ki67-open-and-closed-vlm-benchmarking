from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from itertools import combinations
from pathlib import Path
from typing import Any

from scipy.stats import binomtest, chi2, friedmanchisquare, wilcoxon


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"bcdata": 402, "shid": 700}
CONDITIONS = ("benchmark", "twelve_shot", "qlora")
DISPLAY_NAMES = {
    "benchmark": "Benchmark",
    "twelve_shot": "Twelve-shot",
    "qlora": "QLoRA",
}
METRIC_KEYS = (
    "r2",
    "mse",
    "rmse",
    "mae",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare benchmark, twelve-shot and QLoRA test predictions."
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=REPO_ROOT / "5.results/qwen3vl_32b",
    )
    parser.add_argument(
        "--twelve-shot-root",
        type=Path,
        default=REPO_ROOT / "5.results/qwen3vl_32b_few_shot",
    )
    parser.add_argument("--qlora-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_results(path: Path) -> dict[str, dict[str, float]]:
    records: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "predicted", "true"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path}: {reader.fieldnames}")
        for row in reader:
            image = row["image"].strip()
            if image in records:
                raise ValueError(f"Duplicate image in {path}: {image}")
            records[image] = {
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


def calculate_metrics(records: dict[str, dict[str, float]]) -> dict[str, Any]:
    rows = list(records.values())
    truths = [row["true"] for row in rows]
    predictions = [row["predicted"] for row in rows]
    errors = [prediction - truth for prediction, truth in zip(predictions, truths)]
    mse = statistics.fmean(error * error for error in errors)
    mean_truth = statistics.fmean(truths)
    sst = sum((truth - mean_truth) ** 2 for truth in truths)
    sse = sum(error * error for error in errors)
    confusion = [[0, 0, 0] for _ in range(3)]
    for truth, prediction in zip(truths, predictions):
        confusion[ki67_class(truth)][ki67_class(prediction)] += 1
    precisions = []
    recalls = []
    f1_values = []
    for index in range(3):
        true_positive = confusion[index][index]
        predicted_count = sum(confusion[row][index] for row in range(3))
        support = sum(confusion[index])
        precision = safe_div(true_positive, predicted_count)
        recall = safe_div(true_positive, support)
        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(safe_div(2.0 * precision * recall, precision + recall))
    return {
        "n": len(rows),
        "r2": 1.0 - sse / sst,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": statistics.fmean(abs(error) for error in errors),
        "accuracy": sum(confusion[index][index] for index in range(3)) / len(rows),
        "macro_precision": statistics.fmean(precisions),
        "macro_recall": statistics.fmean(recalls),
        "macro_f1": statistics.fmean(f1_values),
        "confusion_matrix": confusion,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running_maximum = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running_maximum = max(running_maximum, candidate)
        adjusted[index] = running_maximum
    return adjusted


def cochran_q(samples: list[list[int]]) -> tuple[float, float]:
    row_totals = [sum(row) for row in samples]
    column_totals = [sum(row[column] for row in samples) for column in range(3)]
    total = sum(column_totals)
    denominator = 3 * total - sum(value * value for value in row_totals)
    if denominator == 0:
        return 0.0, 1.0
    statistic = 2.0 * (
        3 * sum(value * value for value in column_totals) - total * total
    ) / denominator
    return statistic, float(chi2.sf(statistic, 2))


def paired_tests(
    names: list[str],
    records: dict[str, dict[str, dict[str, float]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    absolute_errors = {
        condition: [
            abs(records[condition][name]["predicted"] - records[condition][name]["true"])
            for name in names
        ]
        for condition in CONDITIONS
    }
    correctness = {
        condition: [
            int(
                ki67_class(records[condition][name]["predicted"])
                == ki67_class(records[condition][name]["true"])
            )
            for name in names
        ]
        for condition in CONDITIONS
    }
    friedman = friedmanchisquare(*(absolute_errors[name] for name in CONDITIONS))
    q_statistic, q_p = cochran_q(
        [list(values) for values in zip(*(correctness[name] for name in CONDITIONS))]
    )
    omnibus = [
        {
            "endpoint": "absolute_error",
            "test": "Friedman",
            "statistic": float(friedman.statistic),
            "p_value": float(friedman.pvalue),
            "significant_0_05": float(friedman.pvalue) < 0.05,
        },
        {
            "endpoint": "classification_correctness",
            "test": "Cochran_Q",
            "statistic": q_statistic,
            "p_value": q_p,
            "significant_0_05": q_p < 0.05,
        },
    ]
    pairwise = []
    for condition_a, condition_b in combinations(CONDITIONS, 2):
        differences = [
            value_b - value_a
            for value_a, value_b in zip(
                absolute_errors[condition_a], absolute_errors[condition_b]
            )
        ]
        wilcoxon_p = 1.0
        wilcoxon_statistic = 0.0
        if any(value != 0.0 for value in differences):
            result = wilcoxon(
                differences,
                zero_method="pratt",
                alternative="two-sided",
            )
            wilcoxon_statistic = float(result.statistic)
            wilcoxon_p = float(result.pvalue)
        a_only = sum(
            value_a == 1 and value_b == 0
            for value_a, value_b in zip(
                correctness[condition_a], correctness[condition_b]
            )
        )
        b_only = sum(
            value_a == 0 and value_b == 1
            for value_a, value_b in zip(
                correctness[condition_a], correctness[condition_b]
            )
        )
        discordant = a_only + b_only
        mcnemar_p = (
            float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue)
            if discordant
            else 1.0
        )
        pairwise.extend(
            [
                {
                    "endpoint": "absolute_error",
                    "test": "Wilcoxon_signed_rank",
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "statistic": wilcoxon_statistic,
                    "p_value_raw": wilcoxon_p,
                    "mean_a": statistics.fmean(absolute_errors[condition_a]),
                    "mean_b": statistics.fmean(absolute_errors[condition_b]),
                    "mean_difference_b_minus_a": statistics.fmean(differences),
                },
                {
                    "endpoint": "classification_correctness",
                    "test": "McNemar_exact",
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "statistic": None,
                    "p_value_raw": mcnemar_p,
                    "a_only_correct": a_only,
                    "b_only_correct": b_only,
                    "discordant_pairs": discordant,
                    "mean_a": statistics.fmean(correctness[condition_a]),
                    "mean_b": statistics.fmean(correctness[condition_b]),
                    "mean_difference_b_minus_a": (
                        statistics.fmean(correctness[condition_b])
                        - statistics.fmean(correctness[condition_a])
                    ),
                },
            ]
        )
    for endpoint in ("absolute_error", "classification_correctness"):
        selected = [row for row in pairwise if row["endpoint"] == endpoint]
        adjusted = holm_adjust([row["p_value_raw"] for row in selected])
        for row, adjusted_p in zip(selected, adjusted):
            row["p_value_holm"] = adjusted_p
            row["significant_holm_0_05"] = adjusted_p < 0.05
    return omnibus, pairwise


def validate_records(
    dataset: str,
    records: dict[str, dict[str, dict[str, float]]],
) -> list[str]:
    expected = EXPECTED[dataset]
    reference_names = set(records["benchmark"])
    if len(reference_names) != expected:
        raise ValueError(f"{dataset}/benchmark has {len(reference_names)} rows")
    for condition in CONDITIONS:
        if len(records[condition]) != expected:
            raise ValueError(f"{dataset}/{condition} has {len(records[condition])} rows")
        if set(records[condition]) != reference_names:
            raise ValueError(f"Image mismatch for {dataset}/{condition}")
    names = sorted(reference_names)
    for name in names:
        reference = records["benchmark"][name]["true"]
        for condition in CONDITIONS[1:]:
            if abs(records[condition][name]["true"] - reference) > 1e-9:
                raise ValueError(
                    f"Ground-truth mismatch: {dataset}/{condition}/{name}"
                )
    return names


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, results: dict[str, Any]) -> None:
    lines = [
        "# Qwen3-VL 32B: benchmark vs. twelve-shot vs. QLoRA",
        "",
        "All metrics use the same held-out test images and two-decimal reference Ki-67 values.",
        "Absolute errors are compared with Friedman and paired Wilcoxon tests. Classification correctness is compared with Cochran's Q and exact McNemar tests. Pairwise p-values use Holm correction within each dataset and endpoint.",
        "",
    ]
    for dataset in ("bcdata", "shid"):
        lines.extend([f"## {dataset}", "", "| Condition | R2 | MAE | RMSE | Accuracy | Macro-F1 |", "|---|---:|---:|---:|---:|---:|"])
        for condition in CONDITIONS:
            values = results[dataset]["metrics"][condition]
            lines.append(
                f"| {DISPLAY_NAMES[condition]} | {values['r2']:.4f} | {values['mae']:.4f} | "
                f"{values['rmse']:.4f} | {values['accuracy']:.4f} | {values['macro_f1']:.4f} |"
            )
        lines.extend(["", "### Omnibus tests", ""])
        for row in results[dataset]["omnibus_tests"]:
            lines.append(
                f"- {row['test']} ({row['endpoint']}): p = {row['p_value']:.6g}."
            )
        lines.extend(["", "### Pairwise tests", ""])
        for row in results[dataset]["pairwise_tests"]:
            lines.append(
                f"- {row['condition_a']} vs. {row['condition_b']}, {row['test']}: "
                f"raw p = {row['p_value_raw']:.6g}, Holm p = {row['p_value_holm']:.6g}."
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation boundary",
            "",
            "The benchmark and twelve-shot conditions used the Q6_K GGUF model through LM Studio. QLoRA inference used the Hugging Face base model loaded in 4-bit NF4 with the trained adapter. Consequently, the QLoRA comparison measures the resulting adapted runtime as a whole and does not isolate adaptation from the quantization/runtime change.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, Any] = {}
    metric_rows = []
    omnibus_rows = []
    pairwise_rows = []
    for dataset in ("bcdata", "shid"):
        records = {
            "benchmark": read_results(
                args.benchmark_root.resolve() / dataset / "ki67_results.csv"
            ),
            "twelve_shot": read_results(
                args.twelve_shot_root.resolve() / dataset / "ki67_results.csv"
            ),
            "qlora": read_results(
                args.qlora_root.resolve() / dataset / "ki67_results.csv"
            ),
        }
        names = validate_records(dataset, records)
        metric_values = {
            condition: calculate_metrics(records[condition])
            for condition in CONDITIONS
        }
        omnibus, pairwise = paired_tests(names, records)
        all_results[dataset] = {
            "metrics": metric_values,
            "omnibus_tests": omnibus,
            "pairwise_tests": pairwise,
        }
        for condition, values in metric_values.items():
            metric_rows.append(
                {
                    "dataset": dataset,
                    "condition": condition,
                    **{
                        key: values[key]
                        for key in ("n", *METRIC_KEYS)
                    },
                    "confusion_matrix": json.dumps(values["confusion_matrix"]),
                }
            )
        omnibus_rows.extend({"dataset": dataset, **row} for row in omnibus)
        pairwise_rows.extend({"dataset": dataset, **row} for row in pairwise)
    write_csv(output_dir / "metrics.csv", metric_rows)
    write_csv(output_dir / "omnibus_tests.csv", omnibus_rows)
    write_csv(output_dir / "pairwise_tests.csv", pairwise_rows)
    (output_dir / "comparison.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    write_report(output_dir / "COMPARISON_REPORT.md", all_results)


if __name__ == "__main__":
    main()
