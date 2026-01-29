import os
import re
import csv
import json
import base64
from datetime import datetime
import matplotlib.pyplot as plt
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if api_key is None:
    raise ValueError("OPENAI_API_KEY not found in environment.")

client = OpenAI(api_key=api_key)

this_dir = os.path.dirname(__file__)
with open(os.path.join(this_dir, "system_prompt.txt"), encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()
with open(os.path.join(this_dir, "user_prompt.txt"), encoding="utf-8") as f:
    USER_PROMPT = f.read()

def extract_predicted_index(text: str) -> float:
    m = re.search(r"Ki[\s-]?67[^%]*?([0-9]+(?:\.[0-9]+)?)\s*%", text, re.I | re.S)
    if m:
        return float(m.group(1))
    perc = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*%", text)
    if perc:
        return float(perc[-1])
    raise ValueError("Ki-67 value not found.")

def calculate_true_index(json_path: str) -> float:
    with open(json_path) as f:
        data = json.load(f)
    pos = sum(1 for c in data if c.get("label_id") == 1)
    neg = sum(1 for c in data if c.get("label_id") == 2)
    return round((pos / (pos + neg)) * 100, 2) if pos + neg else 0.0

def predict_with_gpt(img_path: str) -> tuple[float, str]:
    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    mime = "jpeg" if img_path.lower().endswith((".jpg", ".jpeg")) else "png"
    r = client.chat.completions.create(
        model="gpt-5-2025-08-07",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{img_b64}"}},
                ],
            },
        ],
        seed=64,
        max_completion_tokens=4096,
    )
    content = r.choices[0].message.content
    return extract_predicted_index(content), content

def _find_latest_output_dir(parent: Path) -> Path | None:
    if not parent.exists():
        return None
    candidates = [p for p in parent.iterdir() if p.is_dir() and p.name.startswith("output_")]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)

def _load_processed_from_csv(csv_path: Path) -> set[str]:
    processed: set[str] = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return processed

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None) 
        for row in reader:
            if not row:
                continue
            processed.add(row[0].strip())
    return processed

def main(data_folder: str, out_parent: str | None = None) -> None:
    parent = Path(out_parent).resolve() if out_parent else Path(this_dir)

    latest = _find_latest_output_dir(parent)
    if latest is not None:
        output_dir = latest
        print(f"Resuming previous run in: {output_dir}")
    else:
        timestamp = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
        output_dir = parent / f"output_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Starting new run in: {output_dir}")

    log_path = output_dir / "ki67_log.txt"
    csv_path = output_dir / "ki67_results.csv"
    llm_path = output_dir / "llm_responses.txt"
    plot_path = output_dir / "ki67_pred_vs_true.png"

    processed = _load_processed_from_csv(csv_path)

    trues, preds = [], []
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    try:
                        preds.append(float(row[1]))
                        trues.append(float(row[2]))
                    except ValueError:
                        pass

    with log_path.open("a", encoding="utf-8") as logf, csv_path.open("a", newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        if csv_path.stat().st_size == 0:
            writer.writerow(["image", "predicted", "true"])
            csvf.flush()

        for fname in sorted(os.listdir(data_folder)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            if fname in processed:
                continue

            img_path = os.path.join(data_folder, fname)
            json_path = os.path.join(data_folder, os.path.splitext(fname)[0] + ".json")
            if not os.path.isfile(json_path):
                print(f"JSON missing for {fname}")
                continue

            try:
                true_idx = calculate_true_index(json_path)
                pred_idx, full_resp = predict_with_gpt(img_path)

                with llm_path.open("a", encoding="utf-8") as respf:
                    respf.write(f"\n===== {fname} =====\n{full_resp.strip()}\n")
                    respf.flush()

                logf.write(f"{fname},{pred_idx:.2f},{true_idx:.2f}\n")
                logf.flush()
                writer.writerow([fname, f"{pred_idx:.2f}", f"{true_idx:.2f}"])
                csvf.flush()

                processed.add(fname)
                trues.append(true_idx)
                preds.append(pred_idx)

                print(f"{fname}: predicted {pred_idx:.2f}  true {true_idx:.2f}")
            except Exception as e:
                print(f"Error on {fname}: {e}")

    if trues and preds:
        plt.figure(figsize=(6, 6))
        plt.scatter(trues, preds, marker="x")
        plt.plot([0, 100], [0, 100], color="red", linewidth=1)
        plt.xlabel("True Ki-67 (%)")
        plt.ylabel("Predicted Ki-67 (%)")
        plt.title("Ki-67 Predicted vs True")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()

    print(f"Results saved in {output_dir}")

if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        print(
            "Usage:\n"
            "  python 3.vlm_processing/main_openai.py <processed_dataset> [<output_parent_dir>]\n"
            "Example:\n"
            "  python 3.vlm_processing/main_openai.py "
            "1.data_access/data_sample_BCData/3.data_processed "
            "5.results"
        )
        sys.exit(1)

    data_dir = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) == 3 else None
    main(data_dir, out_dir)
