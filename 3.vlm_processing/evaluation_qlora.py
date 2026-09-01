from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "3.vlm_processing"))
from prediction_parser import extract_predicted_index  # noqa: E402


DATASET_ALIASES = {
    "bcdata": "bcdata",
    "shid": "shidc_b_ki_67",
}
CSV_FIELDS = (
    "image",
    "predicted",
    "true",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "response_time_sec",
    "amortized_response_time_sec",
    "done_reason",
    "predicted_positive_cells",
    "predicted_negative_cells",
    "predicted_total_cells",
    "true_positive_cells",
    "true_negative_cells",
    "true_total_cells",
    "batch_size",
    "parse_reason",
    "seed",
    "temperature",
    "prompt_set",
    "adaptation",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained Qwen3-VL 32B QLoRA adapter on test data."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("bcdata", "shid"),
        default=("bcdata", "shid"),
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def natural_key(value: str | Path) -> tuple[Any, ...]:
    name = Path(value).name
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def annotation_counts(path: Path) -> tuple[int, int]:
    annotations = read_json(path)
    if not isinstance(annotations, list):
        raise ValueError(f"Annotation must contain a list: {path}")
    labels = [item.get("label_id") for item in annotations]
    unexpected = sorted({label for label in labels if label not in {1, 2}})
    if unexpected:
        raise ValueError(f"Unexpected labels {unexpected} in {path}")
    return labels.count(1), labels.count(2)


def collect_samples(directory: Path, expected: int) -> list[dict[str, Any]]:
    images = {path.stem: path for path in directory.glob("*.jpg")}
    annotations = {path.stem: path for path in directory.glob("*.json")}
    if images.keys() != annotations.keys():
        raise ValueError(f"Unpaired test files in {directory}")
    samples = []
    for stem in sorted(images, key=natural_key):
        positive, negative = annotation_counts(annotations[stem])
        total = positive + negative
        samples.append(
            {
                "image": images[stem].resolve(),
                "annotation": annotations[stem].resolve(),
                "true_positive_cells": positive,
                "true_negative_cells": negative,
                "true_total_cells": total,
                "true": round(100.0 * positive / total, 2) if total else 0.0,
            }
        )
    if len(samples) != expected:
        raise ValueError(
            f"Unexpected test count in {directory}: {len(samples)} != {expected}"
        )
    return samples


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_count(text: str, label: str) -> int | None:
    matches = list(
        re.finditer(rf"{label}\s*(?:cells?)?\s*:\s*(\d+)", text, re.IGNORECASE)
    )
    return int(matches[-1].group(1)) if matches else None


def parse_counts(text: str) -> tuple[int | None, int | None, int | None]:
    positive = extract_count(text, "positive")
    negative = extract_count(text, "negative")
    total = extract_count(text, "total")
    if total is None and positive is not None and negative is not None:
        total = positive + negative
    return positive, negative, total


def load_model(config: dict[str, Any]):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one free GPU through CUDA_VISIBLE_DEVICES")
    training = config["training"]
    model_dir = Path(config["model_dir"])
    adapter_dir = Path(config["checkpoint_dir"]) / "final_adapter"
    if not adapter_dir.joinpath("adapter_config.json").is_file():
        raise FileNotFoundError(f"Completed adapter not found: {adapter_dir}")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        quantization_config=quantization,
        device_map={"": 0},
        max_memory={0: str(training["max_gpu_memory"])},
        dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    model.config.use_cache = True
    processor = AutoProcessor.from_pretrained(
        adapter_dir,
        min_pixels=int(training["min_pixels"]),
        max_pixels=int(training["max_pixels"]),
    )
    processor.tokenizer.padding_side = "left"
    return model, processor, adapter_dir


def messages_for(
    image: Path, system_prompt: str, user_prompt: str
) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image)},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


def infer_batch(
    model,
    processor,
    samples: list[dict[str, Any]],
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    messages = [
        messages_for(sample["image"], system_prompt, user_prompt)
        for sample in samples
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to("cuda:0")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    prompt_width = inputs["input_ids"].shape[1]
    generated_only = generated[:, prompt_width:]
    responses = processor.batch_decode(
        generated_only,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    records = []
    for index, (sample, response) in enumerate(zip(samples, responses)):
        response = response.strip()
        prediction = extract_predicted_index(response)
        positive, negative, total = parse_counts(response)
        prompt_tokens = int(inputs["attention_mask"][index].sum().item())
        completion_tokens = int(
            (generated_only[index] != processor.tokenizer.pad_token_id).sum().item()
        )
        records.append(
            {
                "timestamp_utc": utc_now(),
                "image": sample["image"].name,
                "image_path": str(sample["image"]),
                "annotation_path": str(sample["annotation"]),
                "predicted": prediction.value,
                "true": sample["true"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "response_time_sec": elapsed,
                "amortized_response_time_sec": elapsed / len(samples),
                "done_reason": "stop",
                "predicted_positive_cells": positive,
                "predicted_negative_cells": negative,
                "predicted_total_cells": total,
                "true_positive_cells": sample["true_positive_cells"],
                "true_negative_cells": sample["true_negative_cells"],
                "true_total_cells": sample["true_total_cells"],
                "batch_size": len(samples),
                "parse_reason": prediction.reason,
                "raw_parsed_value": prediction.raw_value,
                "seed": seed,
                "temperature": 0.0,
                "prompt_set": 1,
                "adaptation": "QLoRA",
                "raw_response": response,
            }
        )
    del inputs, generated, generated_only
    return records


def infer_with_oom_fallback(
    model,
    processor,
    samples: list[dict[str, Any]],
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    try:
        return infer_batch(
            model,
            processor,
            samples,
            system_prompt,
            user_prompt,
            max_new_tokens,
            seed,
        )
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(samples) == 1:
            raise
        midpoint = len(samples) // 2
        return infer_with_oom_fallback(
            model,
            processor,
            samples[:midpoint],
            system_prompt,
            user_prompt,
            max_new_tokens,
            seed,
        ) + infer_with_oom_fallback(
            model,
            processor,
            samples[midpoint:],
            system_prompt,
            user_prompt,
            max_new_tokens,
            seed,
        )


def write_outputs(output_dir: Path, records: dict[str, dict[str, Any]]) -> None:
    ordered = [records[name] for name in sorted(records, key=natural_key)]
    csv_path = output_dir / "ki67_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in ordered:
            writer.writerow({field: record.get(field, "") for field in CSV_FIELDS})
    with (output_dir / "llm_responses.txt").open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(f"Image: {record['image']}\n")
            handle.write(record["raw_response"] + "\n\n")
    fallback_records = [record for record in ordered if record["parse_reason"]]
    with (output_dir / "ki67_log.txt").open("w", encoding="utf-8") as handle:
        for record in fallback_records:
            handle.write(
                f"image:{record['image']}, reason:{record['parse_reason']}, "
                f"stored_value:{record['predicted']:.2f}\n"
            )


def evaluate_dataset(
    dataset_slug: str,
    config: dict[str, Any],
    model,
    processor,
    output_root: Path,
    system_prompt: str,
    user_prompt: str,
    args: argparse.Namespace,
) -> None:
    dataset_config = config["datasets"][DATASET_ALIASES[dataset_slug]]
    expected = int(dataset_config["expected_test"])
    samples = collect_samples(Path(dataset_config["test_dir"]), expected)
    if args.limit is not None:
        samples = samples[: args.limit]
    output_dir = output_root / dataset_slug
    response_dir = output_dir / "responses"
    response_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, Any]] = {}
    if args.resume:
        for path in response_dir.glob("*.json"):
            record = read_json(path)
            records[record["image"]] = record
    pending = [sample for sample in samples if sample["image"].name not in records]
    started = time.monotonic()
    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset : offset + args.batch_size]
        batch_records = infer_with_oom_fallback(
            model,
            processor,
            batch,
            system_prompt,
            user_prompt,
            args.max_new_tokens,
            int(config["seed"]),
        )
        for record in batch_records:
            records[record["image"]] = record
            write_json(response_dir / f"{Path(record['image']).stem}.json", record)
        write_outputs(output_dir, records)
        completed = len(records)
        elapsed = time.monotonic() - started
        newly_completed = max(1, completed - (len(samples) - len(pending)))
        seconds_per_image = elapsed / newly_completed
        remaining = len(samples) - completed
        status = {
            "state": "running" if remaining else "completed",
            "updated_utc": utc_now(),
            "dataset": dataset_slug,
            "completed": completed,
            "expected": len(samples),
            "progress_percent": 100.0 * completed / len(samples),
            "seconds_per_image_this_run": seconds_per_image,
            "eta_seconds": remaining * seconds_per_image,
            "fallback_count": sum(bool(item["parse_reason"]) for item in records.values()),
            "batch_size_requested": args.batch_size,
        }
        write_json(output_dir / "progress.json", status)
        print(json.dumps(status), flush=True)


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    config = read_json(args.config.resolve())
    set_seed(int(config["seed"]))
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    system_prompt = Path(config["system_prompt"]).read_text(encoding="utf-8").strip()
    user_prompt = Path(config["user_prompt"]).read_text(encoding="utf-8").strip()
    model, processor, adapter_dir = load_model(config)
    write_json(
        output_root / "evaluation_config.json",
        {
            "created_utc": utc_now(),
            "training_config": str(args.config.resolve()),
            "model_dir": config["model_dir"],
            "adapter_dir": str(adapter_dir),
            "physical_gpu": config["physical_gpu"],
            "visible_gpu": 0,
            "seed": config["seed"],
            "temperature": 0.0,
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "batch_size_requested": args.batch_size,
            "datasets": args.datasets,
            "limit": args.limit,
        },
    )
    for dataset in args.datasets:
        evaluate_dataset(
            dataset,
            config,
            model,
            processor,
            output_root,
            system_prompt,
            user_prompt,
            args,
        )


if __name__ == "__main__":
    main()
