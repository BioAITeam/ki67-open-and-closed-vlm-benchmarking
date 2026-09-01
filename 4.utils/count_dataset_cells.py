import argparse
import json
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BCDATA_ROOT = (
    REPO_ROOT / "1.data_access/data_full_BCData/3.data_processed"
)
DEFAULT_SHID_ROOT = (
    REPO_ROOT
    / "1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed"
)


@dataclass(frozen=True)
class SplitCounts:
    name: str
    positive: int
    negative: int
    images: int

    @property
    def total(self) -> int:
        return self.positive + self.negative

    @property
    def average_cells_per_image(self) -> float:
        return self.total / self.images


def image_stems(directory: Path) -> set[str]:
    return {
        path.stem
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".jpg"
    }


def count_split(name: str, directory: Path) -> SplitCounts:
    if not directory.is_dir():
        raise FileNotFoundError(f"Split directory not found: {directory}")

    json_paths = sorted(directory.glob("*.json"))
    json_stems = {path.stem for path in json_paths}
    jpg_stems = image_stems(directory)

    missing_images = sorted(json_stems - jpg_stems)
    missing_annotations = sorted(jpg_stems - json_stems)
    if missing_images or missing_annotations:
        details = []
        if missing_images:
            details.append(f"JSON without JPG: {missing_images[:5]}")
        if missing_annotations:
            details.append(f"JPG without JSON: {missing_annotations[:5]}")
        raise ValueError(f"Incomplete pairs in {directory}: {'; '.join(details)}")

    positive = 0
    negative = 0
    for json_path in json_paths:
        with json_path.open("r", encoding="utf-8") as file:
            annotations = json.load(file)

        if not isinstance(annotations, list):
            raise ValueError(f"Expected a JSON list in {json_path}")

        for annotation in annotations:
            if not isinstance(annotation, dict):
                raise ValueError(f"Invalid annotation in {json_path}: {annotation!r}")

            label_id = annotation.get("label_id")
            if label_id == 1:
                positive += 1
            elif label_id == 2:
                negative += 1
            else:
                raise ValueError(
                    f"Unexpected label_id={label_id!r} in {json_path}. "
                    "Processed data must contain only tumor labels 1 and 2."
                )

    return SplitCounts(
        name=name,
        positive=positive,
        negative=negative,
        images=len(jpg_stems),
    )


def print_dataset(name: str, root: Path, splits: tuple[tuple[str, str], ...]) -> None:
    counts = [count_split(label, root / folder) for label, folder in splits]
    total = SplitCounts(
        name="Total",
        positive=sum(item.positive for item in counts),
        negative=sum(item.negative for item in counts),
        images=sum(item.images for item in counts),
    )

    print(name)
    print(f"Source: {root}")
    print(
        f"{'Set':<12} {'Positive':>12} {'Negative':>12} "
        f"{'Total':>12} {'Images':>10} {'Avg cells/image':>17}"
    )
    print("-" * 80)
    for item in [*counts, total]:
        print(
            f"{item.name:<12} {item.positive:>12,} {item.negative:>12,} "
            f"{item.total:>12,} {item.images:>10,} "
            f"{item.average_cells_per_image:>17.1f}"
        )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count positive and negative tumor cells in the processed BCData "
            "and SHIDC-B-Ki-67 train, validation, and test splits."
        )
    )
    parser.add_argument(
        "--bcdata-root",
        type=Path,
        default=DEFAULT_BCDATA_ROOT,
        help=f"BCData processed-data root (default: {DEFAULT_BCDATA_ROOT})",
    )
    parser.add_argument(
        "--shid-root",
        type=Path,
        default=DEFAULT_SHID_ROOT,
        help=f"SHIDC-B-Ki-67 processed-data root (default: {DEFAULT_SHID_ROOT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print_dataset(
        "BCData",
        args.bcdata_root.resolve(),
        (("Train", "train"), ("Validation", "validation"), ("Test", "test")),
    )
    print_dataset(
        "SHIDC-B-Ki-67 (TILs excluded)",
        args.shid_root.resolve(),
        (("Train", "Train"), ("Validation", "Validation"), ("Test", "Test")),
    )


if __name__ == "__main__":
    main()
