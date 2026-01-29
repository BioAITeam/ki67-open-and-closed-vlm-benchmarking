import os
import re
import csv
import json
import time
import base64
import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple, List, Union, Set, Any
from types import SimpleNamespace
import matplotlib.pyplot as plt
import traceback
import requests

THIS_DIR = Path(__file__).parent
DEFAULT_MODEL = "qwen/qwen3-vl-8b"
LMSTUDIO_BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
DEBUG = False 
DEFAULT_NUM_PREDICT = 1024 
DEFAULT_THINK = False 
USE_THINKING_FALLBACK = True

def debug_print(msg: str) -> None:
    if DEBUG:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[DEBUG {ts}] {msg}")

def extract_predicted_index(txt: str) -> float:
    debug_print("Trying to extract ki67_index from the model's text...")
    debug_print(f"Full response (first 400 chars): {txt[:400]!r}")

    try:
        match = re.search(r"\{.*\}", txt, re.DOTALL)
        if match:
            json_str = match.group()
            debug_print(f"JSON block detected: {json_str[:400]!r}")
            data = json.loads(json_str)
            if "ki67_index" in data:
                val = float(data.get("ki67_index"))
                debug_print(f"ki67_index found in JSON: {val}")
                return val
            else:
                debug_print("JSON found but without 'ki67_index' field.")
    except Exception as e:
        debug_print(f"Failed to parse JSON: {e}")

    pi_lines = re.findall(
        r"Proliferation\s+Index:\s*([0-9]+(?:\.[0-9]+)?)\s*%",
        txt,
        flags=re.IGNORECASE,
    )
    if pi_lines:
        candidate = float(pi_lines[-1])
        if 0.0 <= candidate <= 100.0:
            debug_print(f"Index obtained from 'Proliferation Index:' line: {candidate}")
            return candidate

    ki_lines = re.findall(
        r"Ki-?67\s+index[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%",
        txt,
        flags=re.IGNORECASE,
    )
    if ki_lines:
        candidate = float(ki_lines[-1])
        if 0.0 <= candidate <= 100.0:
            debug_print(f"Index obtained from 'Ki-67 index' line: {candidate}")
            return candidate

    percent_iter = list(re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s*%", txt))
    vals = [m.group(1) for m in percent_iter]
    debug_print(f"Values with '%' found: {vals}")

    if percent_iter:
        chosen = None
        for m in reversed(percent_iter):
            span_start = max(0, m.start() - 40)
            context = txt[span_start:m.end() + 40].lower()
            if ("index" in context) or ("índice" in context) or ("proliferation" in context):
                candidate = float(m.group(1))
                if 0.0 <= candidate <= 100.0:
                    chosen = candidate
                    debug_print(
                        "Using value with '%' near 'index/índice/proliferation': "
                        f"{chosen}"
                    )
                    break
        if chosen is None:
            for m in reversed(percent_iter):
                candidate = float(m.group(1))
                if 0.0 <= candidate <= 100.0:
                    chosen = candidate
                    debug_print(f"Using last value with '%' <=100: {chosen}")
                    break
        if chosen is not None:
            return chosen

    def _extract_named_counts(label: str) -> List[int]:
        pattern = rf"{label}\s+cells[^0-9]{{0,60}}(\d+)"
        found = [int(m.group(1)) for m in re.finditer(pattern, txt, re.IGNORECASE)]
        debug_print(f"Values detected for '{label} cells': {found}")
        return found

    pos_candidates = _extract_named_counts("positive")
    neg_candidates = _extract_named_counts("negative")

    total_candidates: List[int] = []
    for m in re.finditer(r"total\s+cells[^0-9]{0,60}(\d+)", txt, re.IGNORECASE):
        total_candidates.append(int(m.group(1)))
    debug_print(f"Values detected for 'total cells': {total_candidates}")

    if pos_candidates and total_candidates:
        pos = pos_candidates[-1]
        total = total_candidates[-1]
        if 0 < pos <= total:
            idx = round(pos / total * 100.0, 2)
            debug_print(
                f"Calculating index from Positive ({pos}) and Total ({total}): {idx}"
            )
            return idx

    if pos_candidates and neg_candidates:
        pos = pos_candidates[-1]
        neg = neg_candidates[-1]
        total = pos + neg
        if total > 0:
            idx = round(pos / total * 100.0, 2)
            debug_print(
                f"Calculating index from Positive ({pos}) and Negative ({neg}): {idx}"
            )
            return idx

    nums_iter = list(re.finditer(r"(\d+(?:\.\d+)?)", txt))
    nums = [m.group(1) for m in nums_iter]
    debug_print(f"Standalone numbers found: {nums}")
    for m in reversed(nums_iter):
        candidate = float(m.group(1))
        snippet_start = max(0, m.start() - 5)
        snippet = txt[snippet_start:m.end() + 5].lower()
        if "ki-67" in snippet or "ki67" in snippet:
            continue
        if 0.0 <= candidate <= 100.0:
            debug_print(f"Last acceptable candidate number: {candidate}")
            debug_print(f"Using candidate as Ki-67 index: {candidate}")
            return candidate

    raise ValueError("Ki-67 value not found in the model's response.")

def calculate_true_index(json_path: Path) -> float:
    debug_print(f"Calculating true Ki-67 index from: {json_path}")
    with json_path.open(encoding="utf-8") as f:
        data: List[dict] = json.load(f)
    pos = sum(1 for c in data if c.get("label_id") == 1)
    neg = sum(1 for c in data if c.get("label_id") == 2)
    total = pos + neg
    debug_print(f"Positives: {pos}, Negatives: {neg}, Total: {total}")
    return round((pos / total) * 100, 2) if total else 0.0

def encode_image(img: Path) -> str:
    size_bytes = img.stat().st_size
    debug_print(f"Encoding image {img} (size {size_bytes} bytes) to base64...")
    return base64.b64encode(img.read_bytes()).decode()

def _guess_image_mime(img: Path) -> str:
    ext = img.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    return "image/jpeg"

def call_ollama_chat(
    img: Path,
    model_name: str,
    num_predict: int = DEFAULT_NUM_PREDICT,
    think: bool = DEFAULT_THINK,
) -> Tuple[str, Any, float, Any]:
    
    base_dir = THIS_DIR
    sys_path = base_dir / "system_prompt.txt"
    usr_path = base_dir / "user_prompt.txt"

    debug_print(f"Using system_prompt.txt at: {sys_path}")
    debug_print(f"Using user_prompt.txt at:   {usr_path}")
    debug_print(f"Received think parameter: {think} (LM Studio will ignore it)")

    if not sys_path.exists() or not usr_path.exists():
        raise FileNotFoundError(
            f"Prompt files are missing. "
            f"system_prompt.txt exists={sys_path.exists()}, "
            f"user_prompt.txt exists={usr_path.exists()}"
        )

    system_content = sys_path.read_text(encoding="utf-8").strip()
    user_content = usr_path.read_text(encoding="utf-8").strip()

    debug_print(f"System prompt length: {len(system_content)} chars")
    debug_print(f"User prompt length:   {len(user_content)} chars")

    user_content_for_model = user_content

    b64 = encode_image(img)
    mime = _guess_image_mime(img)
    image_data_url = f"data:{mime};base64,{b64}"

    start_time = time.time()
    debug_print(
        f"Calling LM Studio chat.completions with model='{model_name}' "
        f"for image '{img.name}' (max_tokens={num_predict})..."
    )

    url = f"{LMSTUDIO_BASE_URL.rstrip('/')}/chat/completions"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_content_for_model},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url},
                    },
                ],
            },
        ],
        "temperature": 0,
        "max_tokens": num_predict,
        "stream": False,
    }

    debug_print(f"POST {url}")
    debug_print(f"Payload (truncated): {str(payload)[:400]!r}")

    resp = requests.post(url, json=payload, timeout=600)
    duration_sec = time.time() - start_time
    debug_print(f"Response received from LM Studio in {duration_sec:.2f} s.")
    debug_print(f"Status code: {resp.status_code}")

    resp.raise_for_status()
    data = resp.json()
    debug_print(f"Response JSON (first 400 chars): {str(data)[:400]!r}")

    txt = ""
    choices = data.get("choices") or []
    try:
        if choices:
            message = choices[0].get("message") or {}
            txt = message.get("content") or ""
    except Exception as e_attr:
        debug_print(f"Could not extract message.content: {e_attr}")
        txt = ""

    if not txt and USE_THINKING_FALLBACK:
        debug_print("message.content empty; using str(data) as fallback.")
        txt = str(data)

    usage = data.get("usage") or {}
    prompt_toks = usage.get("prompt_tokens", 0)
    comp_toks = usage.get("completion_tokens", 0)
    done_reason = ""
    try:
        if choices:
            done_reason = choices[0].get("finish_reason") or ""
    except Exception:
        done_reason = ""

    debug_print(
        f"prompt_tokens={prompt_toks}, completion_tokens={comp_toks}, "
        f"finish_reason={done_reason!r}"
    )

    stats = SimpleNamespace(
        prompt_eval_count=prompt_toks,
        eval_count=comp_toks,
        done_reason=done_reason,
    )

    meta: dict = data

    debug_print(
        f"Text used for parsing (first 400 chars): {txt[:400]!r}"
    )

    return txt, stats, duration_sec, meta

def main(
    dataset: Path,
    model_name: str,
    parent_out: Union[Path, None] = None,
    resume_dir: Union[Path, None] = None,
    pause_sec: float = 0.0,
    num_predict: int = DEFAULT_NUM_PREDICT,
    think: bool = DEFAULT_THINK,
) -> None:

    debug_print(f"Dataset: {dataset}")
    debug_print(f"Model: {model_name}")
    debug_print(f"Parent out: {parent_out}")
    debug_print(f"Resume dir: {resume_dir}")
    debug_print(f"num_predict (max tokens): {num_predict}")
    debug_print(f"think flag in main (not used by LM Studio): {think}")

    safe_model = model_name.replace("/", "_").replace(":", "_")

    if resume_dir:
        out_dir = resume_dir.resolve()
        debug_print(f"Resuming in existing directory: {out_dir}")
    else:
        ts = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
        base = parent_out.resolve() if parent_out else THIS_DIR

        out_dir = base / f"output_lmstudio_{safe_model}_{ts}"
        debug_print(f"Creating new output directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "ki67_log.txt"
    csv_path = out_dir / "ki67_results.csv"
    llm_path = out_dir / "llm_responses.txt"
    plot_path = out_dir / f"ki67_pred_vs_true_{safe_model}.png"

    debug_print(f"Results log: {log_path}")
    debug_print(f"Results CSV: {csv_path}")
    debug_print(f"LLM responses:    {llm_path}")
    debug_print(f"Plot:           {plot_path}")

    processed: Set[str] = set()
    if csv_path.exists():
        debug_print("Existing CSV found; loading list of processed images...")
        with csv_path.open(encoding="utf-8") as f:
            next(f, None)
            processed = {row.split(",")[0].strip().lower() for row in f if row.strip()}
        debug_print(f"Processed images: {len(processed)}")
    images = sorted(
        p for p in dataset.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    debug_print(f"Total images found in dataset: {len(images)}")

    pending = [p for p in images if p.name.lower() not in processed]
    debug_print(f"Pending images to process: {len(pending)}")

    print(f"--- Starting evaluation with model (LM Studio): {model_name} ---")
    print(f"--- Pending images: {len(pending)} ---")

    with log_path.open("a", encoding="utf-8") as logf, csv_path.open(
        "a", newline="", encoding="utf-8"
    ) as csvf:

        writer = csv.writer(csvf)
        if csv_path.stat().st_size == 0:
            debug_print("Empty CSV, writing header...")
            writer.writerow(
                [
                    "image",
                    "predicted",
                    "true",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "response_time_sec",
                    "done_reason",
                ]
            )
            csvf.flush()

        trues: List[float] = []
        preds: List[float] = []

        for idx, img in enumerate(pending, 1):
            fname = img.name
            json_path = dataset / f"{img.stem}.json"

            debug_print(f"Processing {idx}/{len(pending)}: {fname}")
            debug_print(f"Associated JSON: {json_path}")

            if not json_path.is_file():
                msg = f"[WARN] {fname}: JSON missing - skipping"
                print(msg)
                logf.write(msg + "\n")
                logf.flush()
                continue

            try:
                true_val = calculate_true_index(json_path)

                resp_text, stats, duration, meta = call_ollama_chat(
                    img,
                    model_name,
                    num_predict=num_predict,
                    think=think,
                )

                with llm_path.open("a", encoding="utf-8") as rf:
                    rf.write(f"\n===== {fname} =====\n")
                    rf.write(resp_text)
                    rf.write("\n")

                try:
                    pred_val = extract_predicted_index(resp_text)
                except Exception as parse_err:
                    parse_msg = (
                        f"[PARSE_ERROR] {fname}: {parse_err}. "
                        f"See llm_responses.txt for the full response."
                    )
                    print(parse_msg)
                    logf.write(parse_msg + "\n")
                    logf.flush()
                    pred_val = -1.0 

                log_line = (
                    f"image:{fname}, predicted:{pred_val:.2f}, "
                    f"true:{true_val:.2f}, time:{duration:.2f}s\n"
                )
                logf.write(log_line)
                logf.flush()

                prompt_toks = getattr(stats, "prompt_eval_count", 0)
                comp_toks = getattr(stats, "eval_count", 0)
                done_reason = getattr(stats, "done_reason", "")

                writer.writerow(
                    [
                        fname,
                        f"{pred_val:.2f}",
                        f"{true_val:.2f}",
                        prompt_toks,
                        comp_toks,
                        prompt_toks + comp_toks,
                        f"{duration:.4f}",
                        done_reason,
                    ]
                )
                csvf.flush()

                if pred_val >= 0:
                    trues.append(true_val)
                    preds.append(pred_val)
                    print(
                        f"[OK] {idx}/{len(pending)} {fname} -> Pred: {pred_val}% "
                        f"(Time: {duration:.1f}s)"
                    )
                else:
                    print(
                        f"[SKIP] {idx}/{len(pending)} {fname} -> Invalid prediction (see logs)."
                    )

            except Exception as e:
                err_trace = traceback.format_exc()
                print(f"[ERROR] {fname}: {e}")
                debug_print(f"Full traceback:\n{err_trace}")
                logf.write(f"[ERROR] {fname}: {e}\n{err_trace}\n")
                logf.flush()

            if pause_sec:
                debug_print(
                    f"Pause of {pause_sec} seconds before the next image..."
                )
                time.sleep(pause_sec)

    if trues and preds:
        debug_print("Generating Predicted vs True plot...")
        plt.figure(figsize=(6, 6))
        plt.scatter(trues, preds, marker="x", alpha=0.7)
        plt.plot([0, 100], [0, 100], "r--", linewidth=1)
        plt.xlabel("True Ki-67 (%)")
        plt.ylabel("Predicted Ki-67 (%)")
        plt.title(f"Ki-67 Predicted vs True ({model_name})")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        debug_print(f"Plot saved to: {plot_path}")
    else:
        debug_print("No valid (true, pred) pairs; plot will not be generated.")

if __name__ == "__main__":
    error_log_path = THIS_DIR / "FATAL_ERROR_LOG.txt"
    try:
        if len(sys.argv) < 2:
            print("Usage: python evaluation_lmstudio.py <dataset_path> [output_path] [--model model_name]")
            sys.exit(1)

        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("dataset")
        ap.add_argument("output_parent", nargs="?", default=None)
        ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
        ap.add_argument("--resume")
        ap.add_argument("--pause", type=float, default=0.0)
        ap.add_argument(
            "--max-tokens",
            type=int,
            default=DEFAULT_NUM_PREDICT,
            help="max_tokens for LM Studio (output tokens).",
        )
        ap.add_argument(
            "--thinking",
            type=str,
            default="false",
            choices=["true", "false"],
            help="Flag inherited from Ollama; LM Studio ignores it. "
                 "I keep it only for compatibility.",
        )
        args = ap.parse_args()

        ds = Path(args.dataset).resolve()
        if not ds.is_dir():
            raise FileNotFoundError(f"Dataset not found: {ds}")

        parent_dir = Path(args.output_parent).resolve() if args.output_parent else None
        resume_dir = Path(args.resume).resolve() if args.resume else None

        think_flag = args.thinking.lower() == "true"

        main(
            ds,
            args.model,
            parent_dir,
            resume_dir,
            args.pause,
            num_predict=args.max_tokens,
            think=think_flag,
        )

    except Exception:
        error_msg = traceback.format_exc()
        print("\nCRITICAL FAILURE:\n", error_msg)
        with error_log_path.open("w", encoding="utf-8") as f:
            f.write(error_msg)
        sys.exit(1)
