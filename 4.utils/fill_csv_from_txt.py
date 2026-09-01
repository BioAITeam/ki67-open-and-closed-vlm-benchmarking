import csv
import json
import re
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Set

VLM_PROCESSING_DIR = Path(__file__).resolve().parents[1] / "3.vlm_processing"
if str(VLM_PROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(VLM_PROCESSING_DIR))

from prediction_parser import Ki67Prediction, extract_predicted_index, format_prediction_log

def read_existing_csv(csv_path: Path) -> Tuple[List[Dict[str, str]], Set[str]]:
    if not csv_path.is_file():
        return [], set()

    records, images = [], set()
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image = (row.get("image") or row.get("imagen") or "").strip()
            records.append(row)
            if image:
                images.add(image)
    return records, images

def read_llm_txt(txt_path: Path) -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    current, content = None, []
    re_image = re.compile(r"([^\s]+?\.(?:jpg|jpeg|png))", re.I)

    with txt_path.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("====="):
                if current is not None:
                    blocks[current] = "\n".join(content).strip()
                content = []
                m = re_image.search(line)
                current = m.group(1).strip() if m else None
            else:
                content.append(line.rstrip())

        if current is not None:
            blocks[current] = "\n".join(content).strip()

    return blocks

def calculate_true_index(json_path: Path) -> float:
    with json_path.open() as f:
        data = json.load(f)
    pos = sum(1 for c in data if c.get("label_id") == 1)
    neg = sum(1 for c in data if c.get("label_id") == 2)
    total = pos + neg
    return round((pos / total) * 100, 2) if total else 0.0

def update_csv(csv_path: str, txt_path: str, json_folder: str) -> None:
    csv_path = Path(csv_path).resolve()
    txt_path = Path(txt_path).resolve()
    json_folder = Path(json_folder).resolve()

    if not csv_path.is_file():
        sys.exit(f"Error: CSV '{csv_path}' does not exist.")
    if not txt_path.is_file():
        sys.exit(f"Error: TXT '{txt_path}' does not exist.")
    if not json_folder.is_dir():
        sys.exit(f"Error: JSON folder '{json_folder}' does not exist.")

    output_csv = csv_path.parent / "ki67_results_filled.csv"
    prediction_log_path = csv_path.parent / "ki67_log_prediction.txt"

    existing_records, images_in_csv = read_existing_csv(csv_path)
    if output_csv.is_file():
        filled_records, filled_images = read_existing_csv(output_csv)
        merged_records = filled_records
        merged_images = filled_images
        for row in existing_records:
            image = (row.get("image") or row.get("imagen") or "").strip()
            if image and image not in merged_images:
                merged_records.append(row)
                merged_images.add(image)
        existing_records = merged_records
        images_in_csv = merged_images
    llm_responses = read_llm_txt(txt_path)

    new_rows: List[Tuple[Dict[str, str], Ki67Prediction]] = []

    for image, response_text in llm_responses.items():
        if image in images_in_csv:
            continue  

        prediction = extract_predicted_index(response_text)
        predicted = prediction.value

        json_path = json_folder / f"{Path(image).stem}.json"
        if not json_path.is_file():
            print(f"Warning: JSON not found for {image}; skipped.")
            continue

        actual = calculate_true_index(json_path)
        new_rows.append(
            ({
                "image": image,
                "predicted": f"{predicted:.2f}",
                "true": f"{actual:.2f}",
            }, prediction)
        )
        print(f"{image} → predicted: {predicted:.2f}% | true: {actual:.2f}%")

    fieldnames = ["image", "predicted", "true"]
    with output_csv.open("w", newline="", encoding="utf-8") as f, \
         prediction_log_path.open("a", encoding="utf-8") as prediction_logf:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in existing_records:
            writer.writerow(
                {
                    "image": row.get("image") or row.get("imagen"),
                    "predicted": row.get("predicted") or row.get("predicho"),
                    "true": row.get("true") or row.get("verdadero"),
                }
            )
        for row, prediction in new_rows:
            writer.writerow(row)
            prediction_log = format_prediction_log(row["image"], prediction)
            if prediction_log is not None:
                prediction_logf.write(prediction_log + "\n")
        prediction_logf.flush()

    print(f"\nUpdated CSV saved at: {output_csv}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            "Usage:\n"
            "  python 4.utils/fill_csv_from_txt.py <results.csv> <llm_responses.txt> <json_folder>\n"
            "Example:\n"
            "  python 4.utils/fill_csv_from_txt.py "
            "5.results/gemma3_27b/bcdata/ki67_results.csv "
            "5.results/gemma3_27b/bcdata/llm_responses.txt "
            "1.data_access/data_sample/3.data_processed"
        )
        sys.exit(1)

    csv_in, txt_in, json_dir = sys.argv[1:4]
    update_csv(csv_in, txt_in, json_dir)
