import os, re, csv, json, time, base64, argparse, sys
from datetime import datetime
from pathlib import Path
from typing import Tuple, List, Union, Set
import matplotlib.pyplot as plt
import traceback
import ollama

THIS_DIR = Path(__file__).parent
DEFAULT_MODEL = "qwen2.5vl:32b" 

def extract_predicted_index(txt: str) -> float:
    try:
        match = re.search(r"\{.*\}", txt, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return float(data.get("ki67_index", -1.0))
    except Exception:
        pass

    vals = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*%", txt)
    if vals:
        return float(vals[-1])
    
    nums = re.findall(r"(\d+(?:\.\d+)?)", txt)
    if nums:
        candidate = float(nums[-1])
        if 0 <= candidate <= 100:
            return candidate

    raise ValueError("Ki-67 value not found.")

def calculate_true_index(json_path: Path) -> float:
    with json_path.open(encoding="utf-8") as f:
        data: List[dict] = json.load(f)
    pos = sum(1 for c in data if c.get("label_id") == 1)
    neg = sum(1 for c in data if c.get("label_id") == 2)
    return round((pos / (pos + neg)) * 100, 2) if pos + neg else 0.0

def encode_image(img: Path) -> str: 
    return base64.b64encode(img.read_bytes()).decode()

def predict_with_ollama(img: Path, model_name: str) -> Tuple[float, str, dict, float]:
    base_dir = Path(__file__).parent
    sys_path = base_dir / "system_prompt.txt"
    usr_path = base_dir / "user_prompt.txt"

    if not sys_path.exists() or not usr_path.exists():
        raise FileNotFoundError("Error: Missing system_prompt.txt or user_prompt.txt files")

    system_content = sys_path.read_text(encoding="utf-8").strip()
    user_content = usr_path.read_text(encoding="utf-8").strip()
    b64 = encode_image(img)
    start_time = time.time()
    
    rsp = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user",   "content": user_content, "images": [b64]},
        ],
        options={
            "temperature": 0, 
            "seed": 64, 
            "num_predict": 1024,  
        },
    )
    
    duration_sec = time.time() - start_time
    txt = rsp['message']['content']
    
    stats = rsp if isinstance(rsp, dict) else {}

    return extract_predicted_index(txt), txt, stats, duration_sec

def main(dataset: Path,
         model_name: str,
         parent_out: Union[Path, None] = None,
         resume_dir: Union[Path, None] = None,
         pause_sec: float = 0.0) -> None:

    safe_model = model_name.replace("/", "_").replace(":", "_")
    
    if resume_dir:
        out_dir = resume_dir.resolve()
    else:
        ts = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
        base = parent_out.resolve() if parent_out else THIS_DIR
        out_dir = base / f"output_ollama_{safe_model}_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

    log_path  = out_dir / "ki67_log.txt"
    csv_path  = out_dir / "ki67_results.csv"
    llm_path  = out_dir / "llm_responses.txt"
    plot_path = out_dir / f"ki67_pred_vs_true_{safe_model}.png"

    processed: Set[str] = set()
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            next(f, None)
            processed = {row.split(",")[0].strip().lower() for row in f if row.strip()}

    images  = sorted(p for p in dataset.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    pending = [p for p in images if p.name.lower() not in processed]

    print(f"--- Starting evaluation with model: {model_name} ---")
    print(f"--- Pending images: {len(pending)} ---")

    with log_path.open("a", encoding="utf-8") as logf, \
         csv_path.open("a", newline="", encoding="utf-8") as csvf:

        writer = csv.writer(csvf)
        if csv_path.stat().st_size == 0:
            writer.writerow([
                "image", "predicted", "true",
                "prompt_tokens", "completion_tokens", "total_tokens",
                "response_time_sec"
            ])
            csvf.flush()

        trues: List[float] = []
        preds: List[float] = []

        for idx, img in enumerate(pending, 1):
            fname = img.name
            json_path = dataset / f"{img.stem}.json"
            
            if not json_path.is_file():
                print(f"[WARN] {fname}: JSON missing - skipping")
                continue
                
            try:
                true_val = calculate_true_index(json_path)
                pred_val, resp_text, stats, duration = predict_with_ollama(img, model_name)

                with llm_path.open("a", encoding="utf-8") as rf:
                    rf.write(f"\n===== {fname} =====\n{resp_text}\n")

                logf.write(
                    f"image:{fname}, predicted:{pred_val:.2f}, true:{true_val:.2f}, time:{duration:.2f}s\n"
                )
                logf.flush()
                
                prompt_toks = stats.get('prompt_eval_count', 0) if isinstance(stats, dict) else 0
                comp_toks   = stats.get('eval_count', 0) if isinstance(stats, dict) else 0

                writer.writerow([
                    fname, f"{pred_val:.2f}", f"{true_val:.2f}",
                    prompt_toks, comp_toks,
                    prompt_toks + comp_toks,
                    f"{duration:.4f}"
                ])
                csvf.flush()

                if pred_val >= 0:
                    trues.append(true_val)
                    preds.append(pred_val)
                
                print(f"[OK] {idx}/{len(pending)} {fname} -> Pred: {pred_val}% (Time: {duration:.1f}s)")

            except Exception as e:
                print(f"[ERROR] {fname}: {e}")

            if pause_sec:
                time.sleep(pause_sec)

    if trues and preds:
        plt.figure(figsize=(6, 6))
        plt.scatter(trues, preds, marker="x", alpha=0.7)
        plt.plot([0, 100], [0, 100], "r--", linewidth=1)
        plt.xlabel("True Ki-67 (%)")
        plt.ylabel("Predicted Ki-67 (%)")
        plt.title(f"Ki-67 Predicted vs True ({model_name})")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()

if __name__ == "__main__":
    error_log_path = THIS_DIR / "FATAL_ERROR_LOG.txt"
    try:
        if len(sys.argv) < 2:
            print("Usage: python script.py <dataset_path> [output_path] [--model model_name]")
            sys.exit(1)
        
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("dataset")
        ap.add_argument("output_parent", nargs="?", default=None)
        ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
        ap.add_argument("--resume")
        ap.add_argument("--pause", type=float, default=0.0)
        args = ap.parse_args()

        ds = Path(args.dataset).resolve()
        if not ds.is_dir():
            raise FileNotFoundError(f"Dataset not found: {ds}")

        parent_dir = Path(args.output_parent).resolve() if args.output_parent else None
        resume_dir = Path(args.resume).resolve() if args.resume else None

        main(ds, args.model, parent_dir, resume_dir, args.pause)

    except Exception:
        error_msg = traceback.format_exc()
        print("\nCRITICAL FAILURE:\n", error_msg)
        with error_log_path.open("w", encoding="utf-8") as f:
            f.write(error_msg)
        sys.exit(1)
