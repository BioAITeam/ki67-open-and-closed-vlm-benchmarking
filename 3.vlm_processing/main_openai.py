import os
import csv
import json
import base64
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
from prediction_parser import Ki67Prediction, extract_predicted_index, format_prediction_log

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if api_key is None:
    raise ValueError("OPENAI_API_KEY not found in environment.")

client = OpenAI(api_key=api_key)

MODEL_ALIASES = {
    "gpt-5-mini": "gpt-5-mini",
    "gpt-5-nano": "gpt-5-nano",
    "gpt-5.1": "gpt-5.1-2025-11-13",
    "gpt-5.2": "gpt-5.2",
}
DEFAULT_MODEL = "gpt-5-mini"

this_dir = os.path.dirname(__file__)
with open(os.path.join(this_dir, "system_instruction1.txt"), encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()
with open(os.path.join(this_dir, "user_instruction1.txt"), encoding="utf-8") as f:
    USER_PROMPT = f.read()

def calculate_true_index(json_path: str) -> float:
    with open(json_path) as f:
        data = json.load(f)
    pos = sum(1 for c in data if c.get("label_id") == 1)
    neg = sum(1 for c in data if c.get("label_id") == 2)
    return round((pos / (pos + neg)) * 100, 2) if pos + neg else 0.0

def predict_with_gpt(img_path: str, model_name: str) -> tuple[Ki67Prediction, str]:
    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    mime = "jpeg" if img_path.lower().endswith((".jpg", ".jpeg")) else "png"
    r = client.chat.completions.create(
        model=model_name,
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
    content = r.choices[0].message.content or ""
    return extract_predicted_index(content), content

def _find_latest_output_dir(parent: Path, prefix: str) -> Path | None:
    if not parent.exists():
        return None
    candidates = [p for p in parent.iterdir() if p.is_dir() and p.name.startswith(prefix)]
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

def main(
    data_folder: str,
    out_parent: str | None = None,
    model_alias: str = DEFAULT_MODEL,
    resume_dir: str | None = None,
) -> None:
    parent = Path(out_parent).resolve() if out_parent else Path(this_dir)
    model_name = MODEL_ALIASES[model_alias]
    safe_model = model_alias.replace("/", "_")
    output_prefix = f"output_openai_{safe_model}_date_"

    if resume_dir:
        output_dir = Path(resume_dir).resolve()
        print(f"Resuming previous run in: {output_dir}")
    else:
        latest = _find_latest_output_dir(parent, output_prefix)
        if latest is not None:
            output_dir = latest
            print(f"Resuming previous run in: {output_dir}")
        else:
            timestamp = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
            output_dir = parent / f"{output_prefix}{timestamp}"
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Starting new run in: {output_dir}")

    if not output_dir.is_dir():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    log_path = output_dir / "ki67_log.txt"
    prediction_log_path = output_dir / "ki67_log_prediction.txt"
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

    with log_path.open("a", encoding="utf-8") as logf, \
         prediction_log_path.open("a", encoding="utf-8") as prediction_logf, \
         csv_path.open("a", newline="", encoding="utf-8") as csvf:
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
                prediction, full_resp = predict_with_gpt(img_path, model_name)
                pred_idx = prediction.value

                with llm_path.open("a", encoding="utf-8") as respf:
                    respf.write(f"\n===== {fname} =====\n")
                    respf.write(full_resp)
                    respf.write("\n")
                    respf.flush()

                prediction_log = format_prediction_log(fname, prediction)
                if prediction_log is not None:
                    prediction_logf.write(prediction_log + "\n")
                    prediction_logf.flush()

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

    if len(sys.argv) < 2:
        print(
            "Usage:\n"
            "  python 3.vlm_processing/main_openai.py <processed_dataset> "
            "[<output_parent_dir>] [--model <model>] [--resume <existing_out_dir>]\n"
            "Example:\n"
            "  python 3.vlm_processing/main_openai.py "
            "1.data_access/data_sample_BCData/3.data_processed "
            "5.results --model gpt-5-mini"
        )
        sys.exit(1)

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("dataset")
    ap.add_argument("output_parent", nargs="?", default=None)
    ap.add_argument("--model", choices=sorted(MODEL_ALIASES), default=DEFAULT_MODEL)
    ap.add_argument("--resume")
    args = ap.parse_args()

    data_dir = Path(args.dataset).resolve()
    if not data_dir.is_dir():
        sys.exit(f"[ERROR] Dataset folder not found: {data_dir}")

    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_dir():
            sys.exit(f"[ERROR] Resume directory not found: {resume_path}")
    else:
        resume_path = None

    if args.resume and args.output_parent:
        print("[INFO] --resume given; ignoring <output_parent_dir>")

    main(
        str(data_dir),
        args.output_parent,
        args.model,
        str(resume_path) if resume_path else None,
    )
