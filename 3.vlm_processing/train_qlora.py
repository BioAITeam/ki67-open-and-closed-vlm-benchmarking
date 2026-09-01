from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import random
import socket
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(payload)) + "\n")
        handle.flush()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_versions() -> dict[str, str]:
    packages = ["torch", "transformers", "peft", "bitsandbytes", "accelerate"]
    return {name: importlib.metadata.version(name) for name in packages}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ManifestDataset(Dataset):
    def __init__(self, manifest_path: Path) -> None:
        manifest = load_json(manifest_path)
        self.metadata = manifest["metadata"]
        self.samples = manifest["samples"]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]


class Qwen3VLCollator:
    def __init__(self, processor: AutoProcessor, max_length: int) -> None:
        self.processor = processor
        self.max_length = max_length

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if len(examples) != 1:
            raise ValueError("This run requires per-device batch size 1")
        messages = examples[0]["messages"]
        full = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        prompt = self.processor.apply_chat_template(
            messages[:-1],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt_length = prompt["input_ids"].shape[1]
        full_length = full["input_ids"].shape[1]
        if full_length > self.max_length:
            raise ValueError(
                f"Tokenized sample has {full_length} tokens and exceeds "
                f"max_length={self.max_length}"
            )
        if prompt_length >= full_length:
            raise ValueError(
                f"Assistant target is empty or misaligned: "
                f"prompt={prompt_length}, full={full_length}"
            )
        if not torch.equal(prompt["input_ids"], full["input_ids"][:, :prompt_length]):
            raise ValueError(
                "Input tokens are not an exact prefix of the supervised sequence"
            )
        labels = full["input_ids"].clone()
        labels[:, :prompt_length] = -100
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100
        full["labels"] = labels
        return dict(full)


def trainable_parameter_summary(model: torch.nn.Module) -> dict[str, Any]:
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
    else:
        trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        total = sum(parameter.numel() for parameter in model.parameters())
    return {
        "trainable_parameters": int(trainable),
        "total_parameters_visible": int(total),
        "trainable_percent": 100.0 * trainable / total,
    }


class ProgressCallback(TrainerCallback):
    def __init__(
        self,
        status_path: Path,
        metrics_path: Path,
        initial_status: dict[str, Any],
        train_samples: int,
        validation_samples: int,
        gradient_accumulation_steps: int,
        eval_batch_size: int,
        validation_status_interval: int,
        timezone_name: str,
        checkpoint_dir: Path,
    ) -> None:
        self.status_path = status_path
        self.metrics_path = metrics_path
        self.status = initial_status
        self.train_samples = train_samples
        self.validation_samples = validation_samples
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.validation_steps_total = math.ceil(validation_samples / eval_batch_size)
        self.validation_status_interval = validation_status_interval
        self.timezone = ZoneInfo(timezone_name)
        self.checkpoint_dir = checkpoint_dir
        self.training_started_monotonic: float | None = None
        self.start_global_step = 0
        self.validation_active = False
        self.validation_step = 0

    def persist(self, **updates: Any) -> None:
        self.status.update(updates)
        self.status["last_heartbeat_utc"] = utc_now()
        write_json(self.status_path, self.status)

    def on_train_begin(self, args, state, control, **kwargs):
        self.training_started_monotonic = time.monotonic()
        self.start_global_step = int(state.global_step)
        self.persist(
            state="training",
            phase="training",
            optimizer_step=int(state.global_step),
            optimizer_steps_total=int(state.max_steps),
            progress_percent=(100.0 * state.global_step / state.max_steps),
            resumed_from_step=self.start_global_step,
            validation_steps_total=self.validation_steps_total,
        )

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.persist(phase="training", current_epoch=state.epoch)

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.monotonic() - (self.training_started_monotonic or time.monotonic())
        steps_this_run = int(state.global_step) - self.start_global_step
        eta_seconds = None
        completion_utc = None
        completion_local = None
        seconds_per_step = None
        if steps_this_run > 0:
            seconds_per_step = elapsed / steps_this_run
            eta_seconds = max(0.0, (int(state.max_steps) - int(state.global_step)) * seconds_per_step)
            completion = datetime.now(timezone.utc) + timedelta(seconds=eta_seconds)
            completion_utc = completion.isoformat()
            completion_local = completion.astimezone(self.timezone).isoformat()
        self.persist(
            phase="training",
            current_epoch=state.epoch,
            optimizer_step=int(state.global_step),
            optimizer_steps_total=int(state.max_steps),
            progress_percent=100.0 * state.global_step / state.max_steps,
            elapsed_training_seconds=elapsed,
            average_seconds_per_optimizer_step=seconds_per_step,
            eta_seconds=eta_seconds,
            estimated_completion_utc=completion_utc,
            estimated_completion_local=completion_local,
            approximate_samples_processed=min(
                int(state.global_step) * self.gradient_accumulation_steps,
                int(state.max_steps) * self.gradient_accumulation_steps,
            ),
            cuda_memory_allocated_bytes=torch.cuda.memory_allocated(0),
            cuda_memory_reserved_bytes=torch.cuda.memory_reserved(0),
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        event = {"event": "trainer_log", "timestamp_utc": utc_now(), **logs}
        append_jsonl(self.metrics_path, event)
        tracked = {
            key: value
            for key, value in logs.items()
            if key in {"loss", "grad_norm", "learning_rate", "epoch", "eval_loss"}
        }
        if tracked:
            self.persist(latest_metrics=tracked)

    def on_prediction_step(self, args, state, control, **kwargs):
        if not self.validation_active:
            self.validation_active = True
            self.validation_step = 0
            cycle = int(self.status.get("validation_cycle", 0)) + 1
            self.persist(
                phase="validation",
                validation_cycle=cycle,
                validation_step=0,
                validation_steps_total=self.validation_steps_total,
                validation_progress_percent=0.0,
            )
        self.validation_step += 1
        if (
            self.validation_step % self.validation_status_interval == 0
            or self.validation_step == self.validation_steps_total
        ):
            self.persist(
                phase="validation",
                validation_step=self.validation_step,
                validation_steps_total=self.validation_steps_total,
                validation_progress_percent=(
                    100.0 * self.validation_step / self.validation_steps_total
                ),
            )

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = json_safe(metrics or {})
        history = list(self.status.get("validation_history", []))
        record = {
            "timestamp_utc": utc_now(),
            "epoch": state.epoch,
            "optimizer_step": int(state.global_step),
            **metrics,
        }
        history.append(record)
        best = self.status.get("best_validation")
        eval_loss = metrics.get("eval_loss")
        if eval_loss is not None and (best is None or eval_loss < best["eval_loss"]):
            best = {
                "epoch": state.epoch,
                "optimizer_step": int(state.global_step),
                "eval_loss": eval_loss,
            }
        append_jsonl(
            self.metrics_path,
            {"event": "validation_complete", **record},
        )
        self.validation_active = False
        self.persist(
            phase="finalizing" if state.global_step >= state.max_steps else "training",
            validation_step=self.validation_steps_total,
            validation_progress_percent=100.0,
            validation_history=history,
            best_validation=best,
        )

    def on_save(self, args, state, control, **kwargs):
        checkpoint = self.checkpoint_dir / f"checkpoint-{state.global_step}"
        self.persist(
            latest_checkpoint=str(checkpoint),
            checkpoints_completed=int(self.status.get("checkpoints_completed", 0)) + 1,
        )

    def on_train_end(self, args, state, control, **kwargs):
        self.persist(phase="finalizing", optimizer_step=int(state.global_step))


def load_processor(config: dict[str, Any]) -> AutoProcessor:
    training = config["training"]
    processor = AutoProcessor.from_pretrained(
        Path(config["model_dir"]),
        min_pixels=int(training["min_pixels"]),
        max_pixels=int(training["max_pixels"]),
    )
    processor.tokenizer.model_max_length = int(training["max_length"])
    processor.tokenizer.padding_side = "right"
    return processor


def validate_paths_and_counts(config: dict[str, Any]) -> tuple[ManifestDataset, ManifestDataset]:
    model_dir = Path(config["model_dir"])
    if not model_dir.joinpath("config.json").is_file():
        raise FileNotFoundError(f"Incomplete model directory: {model_dir}")
    train_manifest = Path(config["manifests"]["train"])
    validation_manifest = Path(config["manifests"]["validation"])
    if not train_manifest.is_file() or not validation_manifest.is_file():
        raise FileNotFoundError("Training and validation manifests must be prepared first")
    train_dataset = ManifestDataset(train_manifest)
    validation_dataset = ManifestDataset(validation_manifest)
    expected = config["expected_counts"]
    if len(train_dataset) != int(expected["train"]):
        raise ValueError(f"Training manifest contains {len(train_dataset)} samples")
    if len(validation_dataset) != int(expected["validation"]):
        raise ValueError(f"Validation manifest contains {len(validation_dataset)} samples")
    return train_dataset, validation_dataset


def run_preflight(config_path: Path, config: dict[str, Any]) -> None:
    train_dataset, validation_dataset = validate_paths_and_counts(config)
    processor = load_processor(config)
    collator = Qwen3VLCollator(processor, int(config["training"]["max_length"]))
    checks = []
    for split, dataset in (("train", train_dataset), ("validation", validation_dataset)):
        for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
            sample = dataset[index]
            batch = collator([sample])
            checks.append(
                {
                    "split": split,
                    "manifest_index": index,
                    "sample_id": sample["sample_id"],
                    "sequence_tokens": int(batch["input_ids"].shape[1]),
                    "supervised_tokens": int((batch["labels"] != -100).sum().item()),
                    "pixel_values_shape": list(batch["pixel_values"].shape),
                    "image_grid_thw": batch["image_grid_thw"].tolist(),
                }
            )
    payload = {
        "state": "passed",
        "completed_utc": utc_now(),
        "config": str(config_path),
        "model_dir": config["model_dir"],
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "loss_scope": "assistant response tokens only",
        "checks": checks,
        "packages": package_versions(),
    }
    report_path = Path(config["report_dir"]) / "PREFLIGHT.json"
    write_json(report_path, payload)
    print(json.dumps(payload, indent=2))


def run_training(config_path: Path, config: dict[str, Any]) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected one visible GPU, found {torch.cuda.device_count()}")
    train_dataset, validation_dataset = validate_paths_and_counts(config)
    training = config["training"]
    seed = int(config["seed"])
    report_dir = Path(config["report_dir"])
    log_dir = Path(config["log_dir"])
    checkpoint_dir = Path(config["checkpoint_dir"])
    status_path = report_dir / "TRAINING_STATUS.json"
    metrics_path = log_dir / "trainer_metrics.jsonl"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = get_last_checkpoint(str(checkpoint_dir))
    if last_checkpoint is None:
        metrics_path.write_text("", encoding="utf-8")

    set_seed(seed)
    gpu_properties = torch.cuda.get_device_properties(0)
    status = {
        "state": "loading_model",
        "phase": "loading_model",
        "started_utc": utc_now(),
        "last_heartbeat_utc": utc_now(),
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "config": str(config_path),
        "physical_gpu": int(os.environ.get("PHYSICAL_GPU_INDEX", config["physical_gpu"])),
        "visible_cuda_device": 0,
        "gpu_name": gpu_properties.name,
        "gpu_total_memory_bytes": gpu_properties.total_memory,
        "packages": package_versions(),
        "model_id": config["model_id"],
        "model_dir": config["model_dir"],
        "checkpoint_dir": str(checkpoint_dir),
        "resume_from_checkpoint": last_checkpoint,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "epochs": training["epochs"],
        "seed": seed,
    }
    write_json(status_path, status)
    print(json.dumps(status, indent=2), flush=True)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_storage=torch.uint8,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        Path(config["model_dir"]),
        quantization_config=quantization_config,
        device_map={"": 0},
        max_memory={0: training["max_gpu_memory"]},
        dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    processor = load_processor(config)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora_config = LoraConfig(
        r=int(training["lora_r"]),
        lora_alpha=int(training["lora_alpha"]),
        lora_dropout=float(training["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(?:q_proj|k_proj|v_proj|o_proj)$",
    )
    model = get_peft_model(model, lora_config)
    parameter_summary = trainable_parameter_summary(model)
    if parameter_summary["trainable_parameters"] == 0:
        raise RuntimeError("No trainable LoRA parameters were found")
    model.print_trainable_parameters()
    collator = Qwen3VLCollator(processor, int(training["max_length"]))
    collator([train_dataset[0]])
    collator([validation_dataset[0]])

    status.update(
        {
            "state": "initializing_trainer",
            "phase": "initializing_trainer",
            "model_loaded_utc": utc_now(),
            "parameter_summary": parameter_summary,
            "cuda_memory_allocated_bytes": torch.cuda.memory_allocated(0),
            "cuda_memory_reserved_bytes": torch.cuda.memory_reserved(0),
            "validation_history": [],
            "checkpoints_completed": 0,
        }
    )
    write_json(status_path, status)
    print(json.dumps(status, indent=2), flush=True)

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        overwrite_output_dir=False,
        num_train_epochs=float(training["epochs"]),
        per_device_train_batch_size=int(training["batch_size"]),
        per_device_eval_batch_size=int(training["eval_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        warmup_ratio=float(training["warmup_ratio"]),
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        fp16=True,
        bf16=False,
        tf32=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=int(training["logging_steps"]),
        logging_first_step=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=int(training["save_total_limit"]),
        prediction_loss_only=True,
        eval_accumulation_steps=1,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        dataloader_drop_last=False,
        seed=seed,
        data_seed=seed,
        max_grad_norm=1.0,
        disable_tqdm=True,
    )
    progress_callback = ProgressCallback(
        status_path=status_path,
        metrics_path=metrics_path,
        initial_status=status,
        train_samples=len(train_dataset),
        validation_samples=len(validation_dataset),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        eval_batch_size=int(training["eval_batch_size"]),
        validation_status_interval=int(training["validation_status_interval"]),
        timezone_name=config["timezone"],
        checkpoint_dir=checkpoint_dir,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=processor,
        callbacks=[progress_callback],
    )

    started = time.monotonic()
    result = trainer.train(resume_from_checkpoint=last_checkpoint)
    runtime_seconds = time.monotonic() - started
    final_adapter = checkpoint_dir / "final_adapter"
    trainer.save_model(str(final_adapter))
    processor.save_pretrained(final_adapter)
    trainer.save_state()
    current_status = load_json(status_path)
    completed = {
        **current_status,
        "state": "completed",
        "phase": "completed",
        "completed_utc": utc_now(),
        "runtime_seconds": runtime_seconds,
        "training_metrics": json_safe(result.metrics),
        "final_adapter": str(final_adapter),
        "max_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "max_cuda_memory_reserved_bytes": torch.cuda.max_memory_reserved(0),
    }
    write_json(status_path, completed)
    summary = {
        "experiment_name": config["experiment_name"],
        "state": "completed",
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "epochs": training["epochs"],
        "seed": seed,
        "training_metrics": completed["training_metrics"],
        "validation_history": completed.get("validation_history", []),
        "best_validation": completed.get("best_validation"),
        "checkpoints": sorted(str(path) for path in checkpoint_dir.glob("checkpoint-*")),
        "final_adapter": str(final_adapter),
        "runtime_seconds": runtime_seconds,
    }
    write_json(report_dir / "TRAINING_SUMMARY.json", summary)
    write_json(
        Path(config["experiment_root"]) / "artifacts" / "checkpoint_location.json",
        {
            "checkpoint_dir": str(checkpoint_dir),
            "final_adapter": str(final_adapter),
        },
    )
    print(json.dumps(completed, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_json(config_path)
    if args.preflight_only:
        run_preflight(config_path, config)
        return
    status_path = Path(config["report_dir"]) / "TRAINING_STATUS.json"
    try:
        run_training(config_path, config)
    except BaseException as error:
        failure = load_json(status_path) if status_path.is_file() else {}
        failure.update(
            {
                "state": "failed",
                "phase": "failed",
                "failed_utc": utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        write_json(status_path, failure)
        failure_log = Path(config["log_dir"]) / "failure_traceback.txt"
        failure_log.write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
