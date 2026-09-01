from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest, wilcoxon


DATASETS = ("BCData", "SHIDC-B-Ki-67")
EXPECTED_COUNTS = {"BCData": 402, "SHIDC-B-Ki-67": 700}
METRICS = ("r2", "mae", "mse", "rmse", "accuracy", "macro_f1")
REGRESSION_METRICS = ("r2", "mae", "mse", "rmse")
LEADER_ENDPOINTS = ("mae", "squared_error", "accuracy", "macro_f1")
LEADER_ENDPOINT_METRICS = {
    "mae": "mae",
    "squared_error": "mse",
    "accuracy": "accuracy",
    "macro_f1": "macro_f1",
}
LEADER_ENDPOINT_LABELS = {
    "mae": "MAE",
    "squared_error": "Squared-error family (R2, MSE, and RMSE)",
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    source: str
    paths: dict[str, Path]


@dataclass(frozen=True)
class PlannedComparison:
    comparison_id: str
    dataset: str
    model_a: str
    model_b: str
    rationale: str


@dataclass(frozen=True)
class RandomizationResult:
    pvalue: float
    method: str
    evaluations: int


REGRESSION_PLAN = (
    PlannedComparison(
        "R1",
        "BCData",
        "Qwen3 VL 32B",
        "GPT-4.5",
        "Open-weight regression leader versus the overall BCData regression leader.",
    ),
    PlannedComparison(
        "R2",
        "BCData",
        "Qwen3 VL 32B",
        "GPT-5 mini",
        "Open-weight regression leader versus the strongest currently accessible proprietary comparator by R2 and RMSE.",
    ),
    PlannedComparison(
        "R3",
        "SHIDC-B-Ki-67",
        "Gemini 3 Pro",
        "GPT-4.1 mini",
        "Overall SHIDC-B-Ki-67 regression leader versus the next closed-model tier.",
    ),
    PlannedComparison(
        "R4",
        "SHIDC-B-Ki-67",
        "Gemini 3 Pro",
        "Qwen3 VL 32B",
        "Best closed versus best open-weight regression model on SHIDC-B-Ki-67.",
    ),
)

CLASSIFICATION_PLAN = (
    PlannedComparison(
        "C1",
        "BCData",
        "Qwen3 VL 32B",
        "Claude 3.5 Sonnet",
        "Overall BCData accuracy leader versus the closed-model accuracy leader.",
    ),
    PlannedComparison(
        "C2",
        "BCData",
        "Qwen3 VL 32B",
        "GPT-5.2",
        "Open-weight classification leader versus the closed-model macro-F1 leader.",
    ),
    PlannedComparison(
        "C3",
        "SHIDC-B-Ki-67",
        "Gemini 3 Pro",
        "GPT-5.1",
        "Overall SHIDC-B-Ki-67 classification leader versus the strongest runner-up by macro-F1.",
    ),
    PlannedComparison(
        "C4",
        "SHIDC-B-Ki-67",
        "Gemini 3 Pro",
        "Qwen3 VL 4B",
        "Best closed versus best open-weight classification model on SHIDC-B-Ki-67.",
    ),
)


def script_root() -> Path:
    return Path(__file__).resolve().parent


def discover_current_results_root() -> Path:
    for base in (script_root(), *script_root().parents):
        candidate = base / "5.results"
        if (candidate / "qwen3vl_32b").is_dir() and (candidate / "gemini3-pro").is_dir():
            return candidate.resolve()
    raise FileNotFoundError("Could not locate the current repository 5.results directory.")


def discover_legacy_results_root() -> Path:
    relative = Path("LaTeX/coding/ki67-closed-vlm-benchmarking-main/5.results")
    for base in (script_root(), *script_root().parents):
        candidate = base / relative
        if (candidate / "4.5").is_dir() and (candidate / "claude-3-5-sonnet").is_dir():
            return candidate.resolve()
    raise FileNotFoundError("Could not locate the preserved legacy closed-model results.")


def build_registry(current_root: Path, legacy_root: Path) -> dict[str, ModelSpec]:
    legacy_models = {
        "GPT-4.5": "4.5",
        "GPT-4.1 mini": "4.1-mini-2025-04-14",
        "GPT-4.1": "4.1-2025-04-14",
        "GPT-4o": "4o",
        "Gemini 1.5 Pro": "gemini1.5pro",
        "Gemini 1.5 Flash": "gemini1.5flash",
        "Grok-2 Vision": "grok2vision",
        "Claude 3.5 Sonnet": "claude-3-5-sonnet",
    }
    current_closed = {
        "Gemini 3 Pro": "gemini3-pro",
        "GPT-5.2": "gpt5.2",
        "GPT-5.1": "gpt5.1",
        "GPT-5 mini": "gpt5-mini",
        "GPT-5 nano": "gpt5-nano",
        "Grok-4": "grok-4-0709",
        "Claude Haiku 4.5": "haiku4.5",
    }
    current_open = {
        "Qwen3 VL 32B": "qwen3vl_32b",
        "Qwen3 VL 4B": "qwen3vl_4b",
        "Qwen3 VL 8B": "qwen3vl_8b",
        "Qwen2.5 VL 32B": "qwen2.5vl_32b",
        "Gemma3-27B": "gemma3_27b",
        "Gemma3-12B": "gemma3_12b",
        "Gemma3-4B": "gemma3_4b",
        "LLaVA-Llama3-8B": "llava-llama3_8b",
    }

    registry: dict[str, ModelSpec] = {}
    for name, folder in legacy_models.items():
        registry[name] = ModelSpec(
            name=name,
            family="closed",
            source="preserved legacy closed-model results",
            paths={
                "BCData": legacy_root / folder / "BCData" / "ki67_results.csv",
                "SHIDC-B-Ki-67": legacy_root / folder / "SHIDC-B-Ki-67" / "ki67_results.csv",
            },
        )

    for name, folder in current_closed.items():
        registry[name] = ModelSpec(
            name=name,
            family="closed",
            source="current v2 repository results",
            paths={
                "BCData": current_root / folder / "bcdata" / "ki67_results.csv",
                "SHIDC-B-Ki-67": current_root / folder / "shid" / "ki67_results.csv",
            },
        )

    for name, folder in current_open.items():
        registry[name] = ModelSpec(
            name=name,
            family="open",
            source="current v2 repository results",
            paths={
                "BCData": current_root / folder / "bcdata" / "ki67_results.csv",
                "SHIDC-B-Ki-67": current_root / folder / "shid" / "ki67_results.csv",
            },
        )
    return registry


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing results CSV: {path}")

    frame = pd.read_csv(path)
    columns = {column.lower().strip(): column for column in frame.columns}
    required = {"image", "predicted", "true"}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    out = frame[[columns["image"], columns["predicted"], columns["true"]]].copy()
    out.columns = ["image", "predicted", "true"]
    out["image"] = out["image"].astype(str).str.strip()
    out["predicted"] = pd.to_numeric(out["predicted"], errors="raise")
    out["true"] = pd.to_numeric(out["true"], errors="raise")

    if out["image"].eq("").any():
        raise ValueError(f"{path} contains empty image identifiers.")
    duplicate_images = out.loc[out["image"].duplicated(keep=False), "image"].unique()
    if len(duplicate_images):
        sample = ", ".join(map(str, duplicate_images[:5]))
        raise ValueError(f"{path} contains duplicate image identifiers, including: {sample}")
    values = out[["predicted", "true"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains missing or non-finite numerical values.")
    if ((values < 0.0) | (values > 100.0)).any():
        raise ValueError(f"{path} contains Ki-67 values outside the 0-100 range.")
    return out.sort_values("image").reset_index(drop=True)


def resampling_groups(images: Iterable[str], dataset: str) -> np.ndarray:
    identifiers = np.asarray(list(images), dtype=str)
    if dataset == "BCData":
        return identifiers
    if dataset != "SHIDC-B-Ki-67":
        raise ValueError(f"Unsupported dataset: {dataset}")

    groups = np.asarray([identifier.split("_", 1)[0] for identifier in identifiers], dtype=str)
    invalid = [group for group in np.unique(groups) if not (group.startswith("p") and group[1:].isdigit())]
    if invalid:
        raise ValueError(f"Invalid SHIDC patient identifiers: {invalid[:5]}")
    if len(np.unique(groups)) != 23:
        raise ValueError(f"Expected 23 SHIDC patients, found {len(np.unique(groups))}.")
    return groups


def encode_groups(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_groups, codes = np.unique(groups, return_inverse=True)
    return unique_groups, codes


def bootstrap_weights(
    groups: np.ndarray,
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    unique_groups, codes = encode_groups(groups)
    probabilities = np.full(len(unique_groups), 1.0 / len(unique_groups))
    cluster_counts = rng.multinomial(len(unique_groups), probabilities, size=size)
    return cluster_counts[:, codes].astype(float, copy=False)


def validate_inputs(
    registry: dict[str, ModelSpec],
) -> tuple[dict[tuple[str, str], pd.DataFrame], pd.DataFrame]:
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    audit_rows: list[dict[str, object]] = []

    for model, spec in registry.items():
        for dataset in DATASETS:
            path = spec.paths[dataset]
            frame = read_predictions(path)
            expected = EXPECTED_COUNTS[dataset]
            if len(frame) != expected:
                raise ValueError(f"{model} / {dataset}: expected {expected} rows, found {len(frame)}.")
            groups = resampling_groups(frame["image"], dataset)
            frames[(model, dataset)] = frame
            audit_rows.append(
                {
                    "model": model,
                    "family": spec.family,
                    "dataset": dataset,
                    "source": spec.source,
                    "path": str(path.resolve()),
                    "sha256": file_sha256(path),
                    "expected_rows": expected,
                    "rows": len(frame),
                    "unique_images": frame["image"].nunique(),
                    "prediction_min": frame["predicted"].min(),
                    "prediction_max": frame["predicted"].max(),
                    "reference_min": frame["true"].min(),
                    "reference_max": frame["true"].max(),
                    "resampling_unit": "ROI" if dataset == "BCData" else "patient",
                    "resampling_units": len(np.unique(groups)),
                    "valid": True,
                }
            )

    for dataset in DATASETS:
        reference_model = next(iter(registry))
        reference = frames[(reference_model, dataset)].set_index("image")["true"].sort_index()
        for model in registry:
            candidate = frames[(model, dataset)].set_index("image")["true"].sort_index()
            missing = reference.index.difference(candidate.index)
            extra = candidate.index.difference(reference.index)
            if len(missing) or len(extra):
                raise ValueError(
                    f"{model} / {dataset} has a different image set: "
                    f"{len(missing)} missing and {len(extra)} extra identifiers."
                )
            candidate = candidate.reindex(reference.index)
            if not np.allclose(reference.to_numpy(), candidate.to_numpy(), rtol=0.0, atol=1e-8):
                raise ValueError(f"{model} / {dataset} does not use the common reference values.")

    return frames, pd.DataFrame(audit_rows)


def regression_metrics(true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    residual = pred - true
    mse = float(np.mean(residual**2))
    denominator = float(np.sum((true - np.mean(true)) ** 2))
    return {
        "r2": float(1.0 - np.sum(residual**2) / denominator) if denominator else float("nan"),
        "mae": float(np.mean(np.abs(residual))),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
    }


def weighted_regression_metrics_batch(
    true: np.ndarray,
    pred: np.ndarray,
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    total_weight = np.sum(weights, axis=1)
    residual = pred - true
    weighted_squared_error = np.sum(weights * residual**2, axis=1)
    mse = weighted_squared_error / total_weight
    mean_true = np.sum(weights * true, axis=1) / total_weight
    denominator = np.sum(weights * (true - mean_true[:, None]) ** 2, axis=1)
    ratio = np.divide(
        weighted_squared_error,
        denominator,
        out=np.full_like(denominator, np.nan, dtype=float),
        where=denominator != 0.0,
    )
    return {
        "r2": 1.0 - ratio,
        "mae": np.sum(weights * np.abs(residual), axis=1) / total_weight,
        "mse": mse,
        "rmse": np.sqrt(mse),
    }


def three_class(values: np.ndarray) -> np.ndarray:
    return np.where(values < 16.0, 0, np.where(values < 30.0, 1, 2))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Iterable[int] = (0, 1, 2)) -> float:
    scores: list[float] = []
    for label in labels:
        tp = float(np.sum((y_true == label) & (y_pred == label)))
        fp = float(np.sum((y_true != label) & (y_pred == label)))
        fn = float(np.sum((y_true == label) & (y_pred != label)))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return float(np.mean(scores))


def macro_f1_batch(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    if y_pred.ndim != 2:
        raise ValueError("Batch predictions must be a two-dimensional array.")
    true_rows = np.broadcast_to(y_true, y_pred.shape) if y_true.ndim == 1 else y_true
    scores = np.zeros((y_pred.shape[0], 3), dtype=float)
    for column, label in enumerate((0, 1, 2)):
        true_label = true_rows == label
        pred_label = y_pred == label
        tp = np.sum(true_label & pred_label, axis=1)
        fp = np.sum(~true_label & pred_label, axis=1)
        fn = np.sum(true_label & ~pred_label, axis=1)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
        scores[:, column] = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision, dtype=float),
            where=(precision + recall) != 0.0,
        )
    return np.mean(scores, axis=1)


def weighted_macro_f1_batch(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    scores = np.zeros((weights.shape[0], 3), dtype=float)
    for column, label in enumerate((0, 1, 2)):
        true_label = y_true == label
        pred_label = y_pred == label
        tp = np.sum(weights * (true_label & pred_label), axis=1)
        fp = np.sum(weights * (~true_label & pred_label), axis=1)
        fn = np.sum(weights * (true_label & ~pred_label), axis=1)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0.0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0.0)
        scores[:, column] = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) != 0.0,
        )
    return np.mean(scores, axis=1)


def classification_metrics(true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y_true = three_class(true)
    y_pred = three_class(pred)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
    }


def seeded_rng(seed: int, *parts: str) -> np.random.Generator:
    key = "|".join((str(seed), *parts)).encode("utf-8")
    derived_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], byteorder="little")
    return np.random.default_rng(derived_seed)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_model_metrics(
    true: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
    batch_size: int,
) -> dict[str, tuple[float, float]]:
    estimates = {metric: np.empty(n_boot, dtype=float) for metric in METRICS}
    true_class = three_class(true)
    pred_class = three_class(pred)

    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        weights = bootstrap_weights(groups, rng, stop - start)
        regression = weighted_regression_metrics_batch(true, pred, weights)
        for metric in REGRESSION_METRICS:
            estimates[metric][start:stop] = regression[metric]
        estimates["accuracy"][start:stop] = (
            np.sum(weights * (true_class == pred_class), axis=1) / np.sum(weights, axis=1)
        )
        estimates["macro_f1"][start:stop] = weighted_macro_f1_batch(
            true_class,
            pred_class,
            weights,
        )

    return {metric: percentile_interval(values) for metric, values in estimates.items()}


def build_metric_table(
    registry: dict[str, ModelSpec],
    frames: dict[tuple[str, str], pd.DataFrame],
    seed: int,
    n_boot: int,
    batch_size: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, spec in registry.items():
        for dataset in DATASETS:
            frame = frames[(model, dataset)]
            true = frame["true"].to_numpy(dtype=float)
            pred = frame["predicted"].to_numpy(dtype=float)
            groups = resampling_groups(frame["image"], dataset)
            point = {**regression_metrics(true, pred), **classification_metrics(true, pred)}
            intervals = bootstrap_model_metrics(
                true,
                pred,
                groups,
                seeded_rng(seed, "model-ci", model, dataset),
                n_boot,
                batch_size,
            )
            row: dict[str, object] = {
                "model": model,
                "family": spec.family,
                "dataset": dataset,
                "n": len(frame),
                "resampling_unit": "ROI" if dataset == "BCData" else "patient",
                "resampling_units": len(np.unique(groups)),
            }
            for metric in METRICS:
                row[metric] = point[metric]
                row[f"{metric}_ci_low"] = intervals[metric][0]
                row[f"{metric}_ci_high"] = intervals[metric][1]
            rows.append(row)

    table = pd.DataFrame(rows)
    for dataset in DATASETS:
        mask = table["dataset"] == dataset
        table.loc[mask, "r2_rank"] = table.loc[mask, "r2"].rank(method="min", ascending=False)
        table.loc[mask, "mae_rank"] = table.loc[mask, "mae"].rank(method="min", ascending=True)
        table.loc[mask, "rmse_rank"] = table.loc[mask, "rmse"].rank(method="min", ascending=True)
        table.loc[mask, "accuracy_rank"] = table.loc[mask, "accuracy"].rank(method="min", ascending=False)
        table.loc[mask, "macro_f1_rank"] = table.loc[mask, "macro_f1"].rank(method="min", ascending=False)
    return table.sort_values(["dataset", "r2_rank", "model"]).reset_index(drop=True)


def aligned_arrays(
    frames: dict[tuple[str, str], pd.DataFrame],
    model_a: str,
    model_b: str,
    dataset: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    left = frames[(model_a, dataset)].set_index("image").sort_index()
    right = frames[(model_b, dataset)].set_index("image").sort_index()
    if not left.index.equals(right.index):
        raise ValueError(f"{model_a} and {model_b} do not have identical image sets for {dataset}.")
    if not np.allclose(left["true"].to_numpy(), right["true"].to_numpy(), rtol=0.0, atol=1e-8):
        raise ValueError(f"{model_a} and {model_b} do not share reference values for {dataset}.")
    return (
        left["true"].to_numpy(dtype=float),
        left["predicted"].to_numpy(dtype=float),
        right["predicted"].to_numpy(dtype=float),
        resampling_groups(left.index, dataset),
    )


def bootstrap_regression_differences(
    true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
    batch_size: int,
) -> dict[str, tuple[float, float]]:
    differences = {metric: np.empty(n_boot, dtype=float) for metric in REGRESSION_METRICS}
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        weights = bootstrap_weights(groups, rng, stop - start)
        metrics_a = weighted_regression_metrics_batch(true, pred_a, weights)
        metrics_b = weighted_regression_metrics_batch(true, pred_b, weights)
        for metric in REGRESSION_METRICS:
            differences[metric][start:stop] = metrics_a[metric] - metrics_b[metric]
    return {metric: percentile_interval(values) for metric, values in differences.items()}


def randomization_signs(
    start: int,
    stop: int,
    n_groups: int,
    rng: np.random.Generator,
    exact: bool,
) -> np.ndarray:
    if exact:
        states = np.arange(start, stop, dtype=np.uint64)[:, None]
        bits = (states >> np.arange(n_groups, dtype=np.uint64)) & 1
        return bits.astype(float) * 2.0 - 1.0
    return rng.choice((-1.0, 1.0), size=(stop - start, n_groups))


def exact_signed_sums(values: np.ndarray) -> np.ndarray:
    evaluations = 2 ** len(values)
    subset_sums = np.empty(evaluations, dtype=float)
    subset_sums[0] = 0.0
    populated = 1
    for value in values:
        subset_sums[populated : 2 * populated] = subset_sums[:populated] + value
        populated *= 2
    subset_sums *= 2.0
    subset_sums -= np.sum(values)
    return subset_sums


def exact_signed_vector_sums(values: np.ndarray) -> np.ndarray:
    integer_values = np.asarray(values, dtype=np.int16)
    if not np.array_equal(values, integer_values):
        raise ValueError("Exact vector randomization requires integer-valued contributions")
    if np.max(np.sum(np.abs(integer_values), axis=0), initial=0) > np.iinfo(np.int16).max:
        raise ValueError("Exact vector randomization exceeds int16 range")
    evaluations = 2 ** len(integer_values)
    subset_sums = np.empty((evaluations, integer_values.shape[1]), dtype=np.int16)
    subset_sums[0] = 0
    populated = 1
    for value in integer_values:
        subset_sums[populated : 2 * populated] = subset_sums[:populated] + value
        populated *= 2
    subset_sums *= 2
    subset_sums -= np.sum(integer_values, axis=0, dtype=np.int16)
    return subset_sums


def sign_flip_test(
    paired_differences: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
    batch_size: int,
) -> RandomizationResult:
    observed = abs(float(np.mean(paired_differences)))
    if observed == 0.0:
        return RandomizationResult(1.0, "degenerate", 0)
    extreme = 0
    unique_groups, codes = encode_groups(groups)
    cluster_sums = np.bincount(
        codes,
        weights=paired_differences,
        minlength=len(unique_groups),
    )
    exact = len(unique_groups) <= 23
    evaluations = 2 ** len(unique_groups) if exact else n_permutations
    if exact:
        permuted = np.abs(exact_signed_sums(cluster_sums) / len(paired_differences))
        extreme = int(np.sum(permuted >= observed - 1e-15))
        return RandomizationResult(float(extreme / evaluations), "exact", evaluations)
    effective_batch_size = batch_size
    for start in range(0, evaluations, effective_batch_size):
        stop = min(start + effective_batch_size, evaluations)
        signs = randomization_signs(start, stop, len(unique_groups), rng, exact)
        permuted = np.abs(signs @ cluster_sums / len(paired_differences))
        extreme += int(np.sum(permuted >= observed - 1e-15))
    return RandomizationResult(
        float((extreme + 1) / (evaluations + 1)),
        "monte_carlo",
        evaluations,
    )


def compare_regression(
    plan: PlannedComparison,
    frames: dict[tuple[str, str], pd.DataFrame],
    seed: int,
    n_boot: int,
    n_permutations: int,
    batch_size: int,
) -> dict[str, object]:
    true, pred_a, pred_b, groups = aligned_arrays(frames, plan.model_a, plan.model_b, plan.dataset)
    metrics_a = regression_metrics(true, pred_a)
    metrics_b = regression_metrics(true, pred_b)
    intervals = bootstrap_regression_differences(
        true,
        pred_a,
        pred_b,
        groups,
        seeded_rng(seed, "regression-bootstrap", plan.comparison_id),
        n_boot,
        batch_size,
    )
    absolute_error_difference = np.abs(pred_a - true) - np.abs(pred_b - true)
    randomization = sign_flip_test(
        absolute_error_difference,
        groups,
        seeded_rng(seed, "regression-randomization", plan.comparison_id),
        n_permutations,
        batch_size,
    )
    try:
        wilcoxon_p = float(
            wilcoxon(
                np.abs(pred_a - true),
                np.abs(pred_b - true),
                zero_method="wilcox",
                alternative="two-sided",
            ).pvalue
        )
    except ValueError:
        wilcoxon_p = 1.0

    row: dict[str, object] = {
        "comparison_id": plan.comparison_id,
        "dataset": plan.dataset,
        "model_a": plan.model_a,
        "model_b": plan.model_b,
        "rationale": plan.rationale,
        "n": len(true),
        "resampling_unit": "ROI" if plan.dataset == "BCData" else "patient",
        "resampling_units": len(np.unique(groups)),
        "mae_randomization_p": randomization.pvalue,
        "mae_randomization_method": randomization.method,
        "mae_randomization_evaluations": randomization.evaluations,
        "mae_wilcoxon_p": wilcoxon_p,
    }
    for metric in REGRESSION_METRICS:
        row[f"{metric}_a"] = metrics_a[metric]
        row[f"{metric}_b"] = metrics_b[metric]
        row[f"{metric}_diff_a_minus_b"] = metrics_a[metric] - metrics_b[metric]
        row[f"{metric}_diff_ci_low"] = intervals[metric][0]
        row[f"{metric}_diff_ci_high"] = intervals[metric][1]
    return row


def bootstrap_classification_differences(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
    batch_size: int,
) -> dict[str, tuple[float, float]]:
    accuracy_differences = np.empty(n_boot, dtype=float)
    macro_f1_differences = np.empty(n_boot, dtype=float)
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        weights = bootstrap_weights(groups, rng, stop - start)
        total_weight = np.sum(weights, axis=1)
        accuracy_differences[start:stop] = (
            np.sum(weights * (y_true == pred_a), axis=1) / total_weight
            - np.sum(weights * (y_true == pred_b), axis=1) / total_weight
        )
        macro_f1_differences[start:stop] = weighted_macro_f1_batch(
            y_true,
            pred_a,
            weights,
        ) - weighted_macro_f1_batch(
            y_true,
            pred_b,
            weights,
        )
    return {
        "accuracy": percentile_interval(accuracy_differences),
        "macro_f1": percentile_interval(macro_f1_differences),
    }


def grouped_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    codes: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    matrices = np.zeros((n_groups, 3, 3), dtype=float)
    np.add.at(matrices, (codes, y_true, y_pred), 1.0)
    return matrices


def macro_f1_from_confusion_batch(matrices: np.ndarray) -> np.ndarray:
    matrices = matrices.astype(float, copy=False)
    true_positives = np.diagonal(matrices, axis1=1, axis2=2)
    false_positives = np.sum(matrices, axis=1) - true_positives
    false_negatives = np.sum(matrices, axis=2) - true_positives
    precision = np.divide(
        true_positives,
        true_positives + false_positives,
        out=np.zeros_like(true_positives),
        where=(true_positives + false_positives) != 0.0,
    )
    recall = np.divide(
        true_positives,
        true_positives + false_negatives,
        out=np.zeros_like(true_positives),
        where=(true_positives + false_negatives) != 0.0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0.0,
    )
    return np.mean(f1, axis=1)


def macro_f1_randomization_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
    batch_size: int,
) -> RandomizationResult:
    observed = abs(macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b))
    if observed == 0.0:
        return RandomizationResult(1.0, "degenerate", 0)
    extreme = 0
    unique_groups, codes = encode_groups(groups)
    confusion_a = grouped_confusion_matrices(y_true, pred_a, codes, len(unique_groups))
    confusion_b = grouped_confusion_matrices(y_true, pred_b, codes, len(unique_groups))
    exact = len(unique_groups) <= 23
    evaluations = 2 ** len(unique_groups) if exact else n_permutations
    effective_batch_size = max(batch_size, 262144) if exact else batch_size
    total_confusion = np.sum(confusion_a + confusion_b, axis=0)
    confusion_differences = (confusion_a - confusion_b).reshape(len(unique_groups), -1)
    exact_sums = exact_signed_vector_sums(confusion_differences) if exact else None
    for start in range(0, evaluations, effective_batch_size):
        stop = min(start + effective_batch_size, evaluations)
        if exact:
            signed_differences = exact_sums[start:stop].reshape(-1, 3, 3)
        else:
            signs = randomization_signs(start, stop, len(unique_groups), rng, False)
            signed_differences = (signs @ confusion_differences).reshape(-1, 3, 3)
        permuted_a = total_confusion + signed_differences
        permuted_b = total_confusion - signed_differences
        differences = np.abs(
            macro_f1_from_confusion_batch(permuted_a)
            - macro_f1_from_confusion_batch(permuted_b)
        )
        extreme += int(np.sum(differences >= observed - 1e-15))
    if exact:
        return RandomizationResult(float(extreme / evaluations), "exact", evaluations)
    return RandomizationResult(
        float((extreme + 1) / (evaluations + 1)),
        "monte_carlo",
        evaluations,
    )


def compare_classification(
    plan: PlannedComparison,
    frames: dict[tuple[str, str], pd.DataFrame],
    seed: int,
    n_boot: int,
    n_permutations: int,
    batch_size: int,
) -> dict[str, object]:
    true, raw_pred_a, raw_pred_b, groups = aligned_arrays(
        frames,
        plan.model_a,
        plan.model_b,
        plan.dataset,
    )
    y_true = three_class(true)
    pred_a = three_class(raw_pred_a)
    pred_b = three_class(raw_pred_b)
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    accuracy_a = float(np.mean(correct_a))
    accuracy_b = float(np.mean(correct_b))
    macro_f1_a = macro_f1(y_true, pred_a)
    macro_f1_b = macro_f1(y_true, pred_b)
    intervals = bootstrap_classification_differences(
        y_true,
        pred_a,
        pred_b,
        groups,
        seeded_rng(seed, "classification-bootstrap", plan.comparison_id),
        n_boot,
        batch_size,
    )
    a_correct_b_wrong = int(np.sum(correct_a & ~correct_b))
    a_wrong_b_correct = int(np.sum(~correct_a & correct_b))
    discordant = a_correct_b_wrong + a_wrong_b_correct
    mcnemar_p = (
        float(
            binomtest(
                min(a_correct_b_wrong, a_wrong_b_correct),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant
        else 1.0
    )
    accuracy_randomization = sign_flip_test(
        correct_a.astype(float) - correct_b.astype(float),
        groups,
        seeded_rng(seed, "accuracy-randomization", plan.comparison_id),
        n_permutations,
        batch_size,
    )
    macro_f1_randomization = macro_f1_randomization_test(
        y_true,
        pred_a,
        pred_b,
        groups,
        seeded_rng(seed, "classification-randomization", plan.comparison_id),
        n_permutations,
        batch_size,
    )
    return {
        "comparison_id": plan.comparison_id,
        "dataset": plan.dataset,
        "model_a": plan.model_a,
        "model_b": plan.model_b,
        "rationale": plan.rationale,
        "n": len(y_true),
        "resampling_unit": "ROI" if plan.dataset == "BCData" else "patient",
        "resampling_units": len(np.unique(groups)),
        "accuracy_a": accuracy_a,
        "accuracy_b": accuracy_b,
        "accuracy_diff_a_minus_b": accuracy_a - accuracy_b,
        "accuracy_diff_ci_low": intervals["accuracy"][0],
        "accuracy_diff_ci_high": intervals["accuracy"][1],
        "mcnemar_a_correct_b_wrong": a_correct_b_wrong,
        "mcnemar_a_wrong_b_correct": a_wrong_b_correct,
        "mcnemar_p": mcnemar_p,
        "accuracy_randomization_p": accuracy_randomization.pvalue,
        "accuracy_randomization_method": accuracy_randomization.method,
        "accuracy_randomization_evaluations": accuracy_randomization.evaluations,
        "macro_f1_a": macro_f1_a,
        "macro_f1_b": macro_f1_b,
        "macro_f1_diff_a_minus_b": macro_f1_a - macro_f1_b,
        "macro_f1_diff_ci_low": intervals["macro_f1"][0],
        "macro_f1_diff_ci_high": intervals["macro_f1"][1],
        "macro_f1_randomization_p": macro_f1_randomization.pvalue,
        "macro_f1_randomization_method": macro_f1_randomization.method,
        "macro_f1_randomization_evaluations": macro_f1_randomization.evaluations,
    }


def holm_adjust(pvalues: Iterable[float]) -> list[float]:
    values = list(map(float, pvalues))
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(values) - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def leader_endpoint_randomization(
    endpoint: str,
    dataset: str,
    model_a: str,
    model_b: str,
    frames: dict[tuple[str, str], pd.DataFrame],
    seed: int,
    n_permutations: int,
    batch_size: int,
) -> RandomizationResult:
    true, pred_a, pred_b, groups = aligned_arrays(frames, model_a, model_b, dataset)
    canonical_pair = sorted((model_a, model_b))
    rng = seeded_rng(seed, "leader-vs-all", dataset, endpoint, *canonical_pair)
    if endpoint == "mae":
        differences = np.abs(pred_a - true) - np.abs(pred_b - true)
        return sign_flip_test(differences, groups, rng, n_permutations, batch_size)
    if endpoint == "squared_error":
        differences = (pred_a - true) ** 2 - (pred_b - true) ** 2
        return sign_flip_test(differences, groups, rng, n_permutations, batch_size)

    y_true = three_class(true)
    class_a = three_class(pred_a)
    class_b = three_class(pred_b)
    if endpoint == "accuracy":
        differences = (class_a == y_true).astype(float) - (class_b == y_true).astype(float)
        return sign_flip_test(differences, groups, rng, n_permutations, batch_size)
    if endpoint == "macro_f1":
        return macro_f1_randomization_test(
            y_true,
            class_a,
            class_b,
            groups,
            rng,
            n_permutations,
            batch_size,
        )
    raise ValueError(f"Unsupported leader-comparison endpoint: {endpoint}")


def ordered_family_models(
    metrics: pd.DataFrame,
    dataset: str,
    family: str,
    endpoint: str,
) -> list[str]:
    metric = LEADER_ENDPOINT_METRICS[endpoint]
    ascending = endpoint in {"mae", "squared_error"}
    subset = metrics[(metrics["dataset"] == dataset) & (metrics["family"] == family)]
    return subset.sort_values([metric, "model"], ascending=[ascending, True])["model"].tolist()


def build_leader_comparison_table(
    frames: dict[tuple[str, str], pd.DataFrame],
    metrics: pd.DataFrame,
    seed: int,
    n_permutations: int,
    batch_size: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    metric_lookup = metrics.set_index(["dataset", "model"])

    for dataset in DATASETS:
        for endpoint in LEADER_ENDPOINTS:
            metric = LEADER_ENDPOINT_METRICS[endpoint]
            family_models = {
                family: ordered_family_models(metrics, dataset, family, endpoint)
                for family in ("closed", "open")
            }
            leaders = {family: models[0] for family, models in family_models.items()}
            specifications: list[tuple[str, str, str, str]] = []
            for leader_family in ("closed", "open"):
                leader = leaders[leader_family]
                for comparator_family in (leader_family, "open" if leader_family == "closed" else "closed"):
                    scope = (
                        f"{leader_family}_leader_vs_same_family"
                        if comparator_family == leader_family
                        else f"{leader_family}_leader_vs_{comparator_family}"
                    )
                    for comparator in family_models[comparator_family]:
                        if comparator != leader:
                            specifications.append((scope, leader_family, leader, comparator))

            pair_results: dict[tuple[str, str], RandomizationResult] = {}
            for _, _, leader, comparator in specifications:
                pair_key = tuple(sorted((leader, comparator)))
                if pair_key not in pair_results:
                    pair_results[pair_key] = leader_endpoint_randomization(
                        endpoint,
                        dataset,
                        pair_key[0],
                        pair_key[1],
                        frames,
                        seed,
                        n_permutations,
                        batch_size,
                    )

            ordered_pairs = sorted(pair_results)
            adjusted_values = holm_adjust([pair_results[pair].pvalue for pair in ordered_pairs])
            adjusted_by_pair = dict(zip(ordered_pairs, adjusted_values, strict=True))
            for scope, leader_family, leader, comparator in specifications:
                pair_key = tuple(sorted((leader, comparator)))
                result = pair_results[pair_key]
                leader_row = metric_lookup.loc[(dataset, leader)]
                comparator_row = metric_lookup.loc[(dataset, comparator)]
                rows.append(
                    {
                        "dataset": dataset,
                        "endpoint": endpoint,
                        "endpoint_label": LEADER_ENDPOINT_LABELS[endpoint],
                        "tested_metric": metric,
                        "better_direction": "lower" if endpoint in {"mae", "squared_error"} else "higher",
                        "scope": scope,
                        "leader_family": leader_family,
                        "leader_model": leader,
                        "comparator_family": comparator_row["family"],
                        "comparator_model": comparator,
                        "leader_value": leader_row[metric],
                        "comparator_value": comparator_row[metric],
                        "difference_leader_minus_comparator": leader_row[metric] - comparator_row[metric],
                        "n": int(leader_row["n"]),
                        "resampling_unit": leader_row["resampling_unit"],
                        "resampling_units": int(leader_row["resampling_units"]),
                        "randomization_p": result.pvalue,
                        "holm_p": adjusted_by_pair[pair_key],
                        "randomization_method": result.method,
                        "randomization_evaluations": result.evaluations,
                        "holm_unique_comparisons": len(pair_results),
                        "significant_holm_0_05": adjusted_by_pair[pair_key] < 0.05,
                    }
                )

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bootstrap confidence intervals, planned paired tests, and leader-versus-all comparisons "
            "for the Ki-67 VLM benchmark."
        )
    )
    parser.add_argument("--results-root", type=Path, help="Current v2 repository 5.results directory.")
    parser.add_argument("--legacy-results-root", type=Path, help="Preserved 5.results directory for 8 legacy closed models.")
    parser.add_argument("--output-dir", type=Path, help="Directory for machine-readable outputs.")
    parser.add_argument("--bootstrap", type=int, default=10000, help="Number of paired bootstrap resamples.")
    parser.add_argument("--permutation", type=int, default=20000, help="Number of paired randomizations.")
    parser.add_argument("--batch-size", type=int, default=500, help="Vectorized resampling batch size.")
    parser.add_argument("--seed", type=int, default=20260701, help="Random seed.")
    args = parser.parse_args()
    if args.bootstrap < 1000:
        parser.error("--bootstrap must be at least 1000.")
    if args.permutation < 1000:
        parser.error("--permutation must be at least 1000.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    return args


def main() -> None:
    args = parse_args()
    current_root = (args.results_root or discover_current_results_root()).resolve()
    legacy_root = (args.legacy_results_root or discover_legacy_results_root()).resolve()
    output_dir = (args.output_dir or (script_root() / "outputs")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    registry = build_registry(current_root, legacy_root)
    frames, audit = validate_inputs(registry)
    metrics = build_metric_table(registry, frames, args.seed, args.bootstrap, args.batch_size)

    regression = pd.DataFrame(
        [
            compare_regression(
                plan,
                frames,
                args.seed,
                args.bootstrap,
                args.permutation,
                args.batch_size,
            )
            for plan in REGRESSION_PLAN
        ]
    )
    regression["mae_randomization_holm_p"] = holm_adjust(regression["mae_randomization_p"])
    regression["mae_wilcoxon_holm_p"] = holm_adjust(regression["mae_wilcoxon_p"])

    classification = pd.DataFrame(
        [
            compare_classification(
                plan,
                frames,
                args.seed,
                args.bootstrap,
                args.permutation,
                args.batch_size,
            )
            for plan in CLASSIFICATION_PLAN
        ]
    )
    classification["mcnemar_holm_p"] = holm_adjust(classification["mcnemar_p"])
    classification["accuracy_randomization_holm_p"] = holm_adjust(
        classification["accuracy_randomization_p"]
    )
    classification["macro_f1_randomization_holm_p"] = holm_adjust(
        classification["macro_f1_randomization_p"]
    )

    leader_comparisons = build_leader_comparison_table(
        frames,
        metrics,
        args.seed,
        args.permutation,
        args.batch_size,
    )

    audit.to_csv(output_dir / "input_audit.csv", index=False)
    metrics.to_csv(output_dir / "model_metrics_with_bootstrap_ci.csv", index=False)
    regression.to_csv(output_dir / "regression_paired_comparisons.csv", index=False)
    classification.to_csv(output_dir / "classification_paired_comparisons.csv", index=False)
    leader_comparisons.to_csv(output_dir / "leader_vs_all_pvalues.csv", index=False)

    analysis_command = (
        f"{sys.executable} {Path(__file__).resolve()} "
        f"--results-root {current_root} --legacy-results-root {legacy_root} "
        f"--output-dir {output_dir} --bootstrap {args.bootstrap} "
        f"--permutation {args.permutation} --batch-size {args.batch_size} --seed {args.seed}"
    )
    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "current_results_root": str(current_root),
        "legacy_results_root": str(legacy_root),
        "output_dir": str(output_dir),
        "python_executable": sys.executable,
        "analysis_command": analysis_command,
        "seed": args.seed,
        "bootstrap_resamples": args.bootstrap,
        "paired_randomizations": args.permutation,
        "exact_randomization_max_groups": 23,
        "batch_size": args.batch_size,
        "models": len(registry),
        "model_dataset_files": len(audit),
        "predictions": int(audit["rows"].sum()),
        "expected_counts": EXPECTED_COUNTS,
        "resampling": {
            "BCData": {
                "unit": "ROI",
                "units": 402,
                "case_level_mapping_available": False,
            },
            "SHIDC-B-Ki-67": {
                "unit": "patient",
                "units": 23,
                "images": 700,
                "patient_identifier_source": "image filename prefix",
            },
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "regression_plan": [plan.__dict__ for plan in REGRESSION_PLAN],
        "classification_plan": [plan.__dict__ for plan in CLASSIFICATION_PLAN],
        "leader_vs_all": {
            "endpoints": list(LEADER_ENDPOINTS),
            "displayed_rows": len(leader_comparisons),
            "unique_comparisons_per_dataset_endpoint": 43,
            "holm_scope": "separate correction within each dataset and endpoint",
        },
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Validated {len(registry)} models and {int(audit['rows'].sum()):,} predictions.")
    print(f"Machine-readable outputs: {output_dir}")


if __name__ == "__main__":
    main()
