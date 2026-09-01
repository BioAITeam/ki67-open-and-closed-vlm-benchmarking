#!/usr/bin/env python3

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image


LOW_THRESHOLD = 16.0
HIGH_THRESHOLD = 30.0
EXPECTED_COUNTS = {"bcdata": 402, "shid": 700}
COUNT_INDEX_TOLERANCE = 0.011
MODEL_ID = "qwen3-vl-32b-instruct"
MODEL_ARTIFACT = "Qwen3-VL-32B-Instruct-Q6_K.gguf"
MODEL_SHA256 = "4828ebe1ed6398a1cad8bf7410cf6c7ebd3efe7661a330386a6e06bc0ae63856"
RESPONSE_HEADER_PATTERN = re.compile(r"^===== (.+?) =====\s*$", re.MULTILINE)
POSITIVE_COUNT_PATTERN = re.compile(
    r"^\s*(?:Immunopositive|Positive)\s+(?:cells?|nuclei)\s*:\s*(\d+)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
NEGATIVE_COUNT_PATTERN = re.compile(
    r"^\s*(?:Immunonegative|Negative)\s+(?:cells?|nuclei)\s*:\s*(\d+)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
PANEL_CASES = (
    ("exact_index", "bcdata", "9.jpg"),
    ("close", "bcdata", "272.jpg"),
    ("major_discrepancy", "bcdata", "3.jpg"),
    ("exact_index", "shid", "p14_0002_11.jpg"),
    ("close", "shid", "p14_0052_10.jpg"),
    ("major_discrepancy", "shid", "p4_0055_11.jpg"),
)


@dataclass(frozen=True)
class DatasetConfig:
    key: str
    display_name: str
    image_dir: Path
    results_csv: Path
    responses_txt: Path


@dataclass(frozen=True)
class Prediction:
    dataset_key: str
    dataset: str
    image: str
    predicted: float
    truth: float
    predicted_class: str
    true_class: str
    absolute_error: float
    image_path: Path
    reference_positive: int
    reference_negative: int
    predicted_positive: int
    predicted_negative: int
    predicted_count_index: float
    predicted_count_difference: float
    predicted_counts_consistent: bool

    @property
    def reference_total(self) -> int:
        return self.reference_positive + self.reference_negative

    @property
    def predicted_total(self) -> int:
        return self.predicted_positive + self.predicted_negative

    @property
    def cell_count_l1_error(self) -> int:
        return abs(self.reference_positive - self.predicted_positive) + abs(
            self.reference_negative - self.predicted_negative
        )


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[1]
    default_output = default_repo / "5.results/qwen3vl_32b/error_analysis"
    parser = argparse.ArgumentParser(
        description="Create a 2x3 panel of exact-index, close, and discrepant Ki-67 predictions."
    )
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--output-stem", default="qwen3vl_32b_error_examples_2x3")
    parser.add_argument("--text-font-size", type=float, default=12.5)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def ki67_class(value: float) -> str:
    if value < LOW_THRESHOLD:
        return "low"
    if value < HIGH_THRESHOLD:
        return "medium"
    return "high"


def dataset_configs(repo_root: Path) -> tuple[DatasetConfig, ...]:
    return (
        DatasetConfig(
            key="bcdata",
            display_name="BCData",
            image_dir=repo_root
            / "1.data_access/data_full_BCData/3.data_processed/test",
            results_csv=repo_root
            / "5.results/qwen3vl_32b/bcdata/ki67_results.csv",
            responses_txt=repo_root
            / "5.results/qwen3vl_32b/bcdata/llm_responses.txt",
        ),
        DatasetConfig(
            key="shid",
            display_name="SHIDC-B-Ki-67",
            image_dir=repo_root
            / "1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Test",
            results_csv=repo_root
            / "5.results/qwen3vl_32b/shid/ki67_results.csv",
            responses_txt=repo_root
            / "5.results/qwen3vl_32b/shid/llm_responses.txt",
        ),
    )


def load_response_counts(path: Path) -> dict[str, tuple[int, int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing response file: {path}")

    text = path.read_text(encoding="utf-8")
    headers = list(RESPONSE_HEADER_PATTERN.finditer(text))
    counts = {}
    for index, header in enumerate(headers):
        image_name = header.group(1).strip()
        block_end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        block = text[header.end():block_end]
        positive_matches = POSITIVE_COUNT_PATTERN.findall(block)
        negative_matches = NEGATIVE_COUNT_PATTERN.findall(block)
        if not positive_matches or not negative_matches:
            continue
        if image_name in counts:
            raise ValueError(f"Duplicate response block for {image_name} in {path}")
        counts[image_name] = (int(positive_matches[-1]), int(negative_matches[-1]))
    return counts


def load_reference_counts(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing annotation file: {path}")
    with path.open(encoding="utf-8") as handle:
        annotations = json.load(handle)
    if not isinstance(annotations, list):
        raise ValueError(f"Expected a list of annotations in {path}")

    positive = sum(item.get("label_id") == 1 for item in annotations)
    negative = sum(item.get("label_id") == 2 for item in annotations)
    return positive, negative


def percentage_from_counts(positive: int, negative: int) -> float:
    total = positive + negative
    return 100.0 * positive / total if total else 0.0


def load_predictions(config: DatasetConfig) -> list[Prediction]:
    if not config.results_csv.is_file():
        raise FileNotFoundError(f"Missing results file: {config.results_csv}")
    if not config.image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {config.image_dir}")

    response_counts = load_response_counts(config.responses_txt)
    predictions = []
    seen_images = set()
    with config.results_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "predicted", "true"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Required columns {sorted(required)} not found in {config.results_csv}")

        for row in reader:
            image_name = row["image"].strip()
            if image_name in seen_images:
                raise ValueError(f"Duplicate prediction for {image_name} in {config.results_csv}")
            seen_images.add(image_name)

            predicted = float(row["predicted"])
            truth = float(row["true"])
            if not 0.0 <= predicted <= 100.0 or not 0.0 <= truth <= 100.0:
                raise ValueError(f"Out-of-range Ki-67 value for {image_name}")

            image_path = config.image_dir / image_name
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing test image: {image_path}")
            annotation_path = image_path.with_suffix(".json")
            reference_positive, reference_negative = load_reference_counts(annotation_path)
            if image_name not in response_counts:
                raise ValueError(f"Cell counts not found in the response for {image_name}")
            predicted_positive, predicted_negative = response_counts[image_name]

            reference_index = percentage_from_counts(reference_positive, reference_negative)
            predicted_index = percentage_from_counts(predicted_positive, predicted_negative)
            if abs(reference_index - truth) > COUNT_INDEX_TOLERANCE:
                raise ValueError(f"Reference counts do not reproduce the Ki-67 value for {image_name}")
            predicted_count_difference = abs(predicted_index - predicted)

            predictions.append(
                Prediction(
                    dataset_key=config.key,
                    dataset=config.display_name,
                    image=image_name,
                    predicted=predicted,
                    truth=truth,
                    predicted_class=ki67_class(predicted),
                    true_class=ki67_class(truth),
                    absolute_error=abs(predicted - truth),
                    image_path=image_path,
                    reference_positive=reference_positive,
                    reference_negative=reference_negative,
                    predicted_positive=predicted_positive,
                    predicted_negative=predicted_negative,
                    predicted_count_index=predicted_index,
                    predicted_count_difference=predicted_count_difference,
                    predicted_counts_consistent=(
                        predicted_count_difference <= COUNT_INDEX_TOLERANCE
                    ),
                )
            )

    expected_count = EXPECTED_COUNTS[config.key]
    if len(predictions) != expected_count:
        raise ValueError(
            f"Expected {expected_count} predictions for {config.display_name}, found {len(predictions)}"
        )
    return predictions


def select_panels(
    predictions_by_dataset: dict[str, list[Prediction]],
) -> list[tuple[str, str, str, Prediction]]:
    lookup = {
        dataset_key: {prediction.image: prediction for prediction in predictions}
        for dataset_key, predictions in predictions_by_dataset.items()
    }
    panels = []
    letters = iter("ABCDEF")
    seen_images = set()
    for selection_type, dataset_key, image_name in PANEL_CASES:
        if image_name in seen_images:
            raise ValueError(f"Duplicate curated image: {image_name}")
        seen_images.add(image_name)
        try:
            prediction = lookup[dataset_key][image_name]
        except KeyError as error:
            raise ValueError(f"Curated image not found: {dataset_key}/{image_name}") from error
        if not prediction.predicted_counts_consistent:
            raise ValueError(f"Inconsistent predicted count/index pair for {image_name}")

        if selection_type == "exact_index" and prediction.absolute_error > 0.005:
            raise ValueError(f"Exact-index panel does not reproduce Ki-67: {image_name}")
        if selection_type == "close" and not 0 < prediction.cell_count_l1_error <= 3:
            raise ValueError(f"Close panel exceeds the count-error limit: {image_name}")
        if selection_type == "major_discrepancy" and prediction.absolute_error < 15.0:
            raise ValueError(f"Major-discrepancy criterion not met: {image_name}")

        panels.append((next(letters), selection_type, selection_type, prediction))
    return panels


def write_manifest(
    panels: list[tuple[str, str, str, Prediction]],
    output_path: Path,
    repo_root: Path,
) -> None:
    fieldnames = (
        "model_id",
        "model_artifact",
        "model_sha256",
        "panel",
        "row_category",
        "dataset",
        "outcome",
        "image",
        "true_ki67",
        "predicted_ki67",
        "absolute_error",
        "true_class",
        "predicted_class",
        "reference_positive",
        "reference_negative",
        "reference_total",
        "predicted_positive",
        "predicted_negative",
        "predicted_total",
        "predicted_count_ki67",
        "predicted_count_difference",
        "predicted_counts_consistent",
        "cell_count_l1_error",
        "image_path",
        "source_results_csv",
        "source_responses_txt",
    )
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for panel, category, outcome, prediction in panels:
            writer.writerow(
                {
                    "model_id": MODEL_ID,
                    "model_artifact": MODEL_ARTIFACT,
                    "model_sha256": MODEL_SHA256,
                    "panel": panel,
                    "row_category": category,
                    "dataset": prediction.dataset,
                    "outcome": outcome,
                    "image": prediction.image,
                    "true_ki67": f"{prediction.truth:.2f}",
                    "predicted_ki67": f"{prediction.predicted:.2f}",
                    "absolute_error": f"{prediction.absolute_error:.2f}",
                    "true_class": prediction.true_class,
                    "predicted_class": prediction.predicted_class,
                    "reference_positive": prediction.reference_positive,
                    "reference_negative": prediction.reference_negative,
                    "reference_total": prediction.reference_total,
                    "predicted_positive": prediction.predicted_positive,
                    "predicted_negative": prediction.predicted_negative,
                    "predicted_total": prediction.predicted_total,
                    "predicted_count_ki67": f"{prediction.predicted_count_index:.2f}",
                    "predicted_count_difference": f"{prediction.predicted_count_difference:.4f}",
                    "predicted_counts_consistent": prediction.predicted_counts_consistent,
                    "cell_count_l1_error": prediction.cell_count_l1_error,
                    "image_path": prediction.image_path.relative_to(repo_root).as_posix(),
                    "source_results_csv": (
                        f"5.results/qwen3vl_32b/{prediction.dataset_key}/ki67_results.csv"
                    ),
                    "source_responses_txt": (
                        f"5.results/qwen3vl_32b/{prediction.dataset_key}/llm_responses.txt"
                    ),
                }
            )


def create_figure(
    panels: list[tuple[str, str, str, Prediction]],
    png_path: Path,
    pdf_path: Path,
    dpi: int,
    text_font_size: float,
) -> None:
    figure = plt.figure(figsize=(7.4, 6.1), facecolor="white")
    grid = figure.add_gridspec(
        2,
        3,
        left=0.008,
        right=0.992,
        bottom=0.008,
        top=0.992,
        wspace=0.025,
        hspace=0.055,
    )
    for index, (panel, _, _, prediction) in enumerate(panels):
        row, column = divmod(index, 3)
        panel_grid = grid[row, column].subgridspec(
            2, 1, height_ratios=(1.0, 0.34), hspace=0.015
        )
        image_axis = figure.add_subplot(panel_grid[0])
        text_axis = figure.add_subplot(panel_grid[1])
        with Image.open(prediction.image_path) as source:
            image = source.convert("RGB")
            image_axis.imshow(image)
        image_axis.set_axis_off()
        image_axis.text(
            0.025,
            0.975,
            panel,
            transform=image_axis.transAxes,
            ha="left",
            va="top",
            fontsize=17,
            fontweight="bold",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.0},
        )
        text_axis.set_facecolor("white")
        text_axis.set_axis_off()
        count_table = text_axis.table(
            cellText=(
                ("", "+", "-", "N", "Ki-67"),
                (
                    "Ref.",
                    str(prediction.reference_positive),
                    str(prediction.reference_negative),
                    str(prediction.reference_total),
                    f"{prediction.truth:.2f}%",
                ),
                (
                    "Pred.",
                    str(prediction.predicted_positive),
                    str(prediction.predicted_negative),
                    str(prediction.predicted_total),
                    f"{prediction.predicted:.2f}%",
                ),
            ),
            cellLoc="center",
            colWidths=(0.19, 0.13, 0.13, 0.15, 0.40),
            bbox=(0.0, 0.0, 1.0, 1.0),
        )
        count_table.auto_set_font_size(False)
        count_table.set_fontsize(text_font_size)
        for (table_row, table_column), cell in count_table.get_celld().items():
            cell.set_linewidth(0.0)
            cell.set_edgecolor("white")
            cell.set_facecolor("white")
            cell.PAD = 0.02
            if table_row == 0 or table_column == 0:
                cell.set_text_props(fontweight="bold")

    figure.savefig(png_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.01)
    figure.savefig(pdf_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = {}
    for config in dataset_configs(repo_root):
        loaded[config.key] = load_predictions(config)

    panels = select_panels(loaded)
    manifest_path = output_dir / "selected_cases.csv"
    png_path = output_dir / f"{args.output_stem}.png"
    pdf_path = output_dir / f"{args.output_stem}.pdf"

    write_manifest(panels, manifest_path, repo_root)
    create_figure(panels, png_path, pdf_path, args.dpi, args.text_font_size)

    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
