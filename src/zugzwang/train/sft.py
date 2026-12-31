"""Portable Stage 1 QLoRA SFT trainer (local smoke test & Amazon SageMaker ml.g5.xlarge)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingPaths:
    """Resolved train/val/output paths across local execution and SageMaker channels."""

    train_file: Path
    val_file: Path
    output_dir: Path


def load_sft_config(config_path: Path) -> dict[str, Any]:
    """Load and validate required top-level sections of configs/sft.yaml."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for section in ("model", "qlora", "training"):
        if section not in cfg:
            raise ValueError(f"Missing required section '{section}' in {config_path}")
    return cfg


def resolve_training_paths(
    *,
    train_file: Path | None = None,
    val_file: Path | None = None,
    output_dir: Path | None = None,
) -> TrainingPaths:
    """Resolve I/O paths, preferring explicit CLI args, then SageMaker SM_* env vars."""
    sm_train_dir = os.getenv("SM_CHANNEL_TRAIN")
    sm_val_dir = os.getenv("SM_CHANNEL_VAL")
    sm_model_dir = os.getenv("SM_MODEL_DIR")

    resolved_train = (
        train_file
        if train_file is not None
        else (
            Path(sm_train_dir) / "train_sft.jsonl"
            if sm_train_dir
            else Path("data/processed/train_sft.jsonl")
        )
    )
    resolved_val = (
        val_file
        if val_file is not None
        else (
            Path(sm_val_dir) / "val_sft.jsonl"
            if sm_val_dir
            else Path("data/processed/val_sft.jsonl")
        )
    )
    resolved_out = (
        output_dir
        if output_dir is not None
        else (Path(sm_model_dir) if sm_model_dir else Path("outputs/sft"))
    )

    return TrainingPaths(
        train_file=resolved_train,
        val_file=resolved_val,
        output_dir=resolved_out,
    )


def load_jsonl_messages(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read chat-format SFT records and keep only prompt/completion messages."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            messages = item["messages"]
            if len(messages) != 3 or messages[-1]["role"] != "assistant":
                raise ValueError(f"Expected 3-turn system/user/assistant messages in {path}")
            rows.append(
                {
                    "prompt": messages[:2],
                    "completion": [messages[2]],
                    "messages": messages,
                }
            )
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No SFT records found in {path}")
    return rows


def find_latest_checkpoint(checkpoint_dir: Path) -> str | None:
    """Return the latest Hugging Face checkpoint-* directory for Spot resumption."""
    if not checkpoint_dir.is_dir():
        return None
    checkpoints: list[tuple[int, Path]] = []
    for child in checkpoint_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            suffix = child.name.removeprefix("checkpoint-")
            if suffix.isdigit():
                checkpoints.append((int(suffix), child))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda item: item[0])
    return str(checkpoints[-1][1])


def run_sft_training(
    cfg: dict[str, Any],
    paths: TrainingPaths,
    *,
    smoke_test: bool = False,
    max_steps: int = -1,
    merge_and_save: bool | None = None,
) -> dict[str, Any]:
    """Execute QLoRA SFT with completion-only loss using Transformers + PEFT + TRL."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    model_cfg = cfg["model"]
    qlora_cfg = cfg["qlora"]
    train_cfg = cfg["training"]
    seed = int(cfg.get("seed", 42))

    train_limit = 16 if smoke_test else None
    val_limit = 8 if smoke_test else None
    train_rows = load_jsonl_messages(paths.train_file, limit=train_limit)
    val_rows = load_jsonl_messages(paths.val_file, limit=val_limit)

    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    base_model_id = str(model_cfg["base_model_id"])
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = (
        torch.bfloat16 if str(qlora_cfg["bnb_4bit_compute_dtype"]) == "bfloat16" else torch.float16
    )
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(qlora_cfg["load_in_4bit"]),
        bnb_4bit_quant_type=str(qlora_cfg["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(qlora_cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=bool(train_cfg["gradient_checkpointing"]),
    )

    peft_config = LoraConfig(
        r=int(qlora_cfg["r"]),
        lora_alpha=int(qlora_cfg["lora_alpha"]),
        lora_dropout=float(qlora_cfg["lora_dropout"]),
        target_modules=list(qlora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    sm_checkpoint_dir = Path("/opt/ml/checkpoints")
    checkpoint_dir = (
        sm_checkpoint_dir if sm_checkpoint_dir.is_dir() else (paths.output_dir / "checkpoints")
    )
    effective_max_steps = 2 if (smoke_test and max_steps < 0) else max_steps
    use_bf16 = (
        bool(train_cfg["bf16"]) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    )

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": 1 if smoke_test else float(train_cfg["num_train_epochs"]),
        "max_steps": effective_max_steps,
        "per_device_train_batch_size": 1
        if smoke_test
        else int(train_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": 1
        if smoke_test
        else int(train_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": 1
        if smoke_test
        else int(train_cfg["gradient_accumulation_steps"]),
        "learning_rate": float(train_cfg["learning_rate"]),
        "warmup_ratio": float(train_cfg["warmup_ratio"]),
        "weight_decay": float(train_cfg["weight_decay"]),
        "lr_scheduler_type": str(train_cfg["lr_scheduler_type"]),
        "bf16": use_bf16,
        "fp16": (not use_bf16) and torch.cuda.is_available(),
        "gradient_checkpointing": bool(train_cfg["gradient_checkpointing"]),
        "optim": str(train_cfg["optim"]),
        "logging_steps": 1 if smoke_test else int(train_cfg["logging_steps"]),
        "eval_strategy": "steps",
        "eval_steps": 2 if smoke_test else int(train_cfg["eval_steps"]),
        "save_strategy": "steps",
        "save_steps": 2 if smoke_test else int(train_cfg["save_steps"]),
        "save_total_limit": int(train_cfg["save_total_limit"]),
        "seed": seed,
        "report_to": "none",
    }

    # Support TRL >=0.15 (max_length + completion_only_loss) and older TRL (max_seq_length)
    sig = inspect.signature(SFTConfig.__init__)
    if "max_length" in sig.parameters:
        sft_kwargs["max_length"] = int(model_cfg["max_seq_length"])
    elif "max_seq_length" in sig.parameters:
        sft_kwargs["max_seq_length"] = int(model_cfg["max_seq_length"])

    if "completion_only_loss" in sig.parameters:
        sft_kwargs["completion_only_loss"] = True
        train_ds = train_ds.remove_columns(["messages"])
        val_ds = val_ds.remove_columns(["messages"])
    else:
        train_ds = train_ds.remove_columns(["prompt", "completion"])
        val_ds = val_ds.remove_columns(["prompt", "completion"])

    training_args = SFTConfig(**sft_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_config,
    }
    trainer_sig = inspect.signature(SFTTrainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    resume_ckpt = None if smoke_test else find_latest_checkpoint(checkpoint_dir)
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    eval_metrics = trainer.evaluate()

    adapter_dir = paths.output_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    should_merge = (
        bool(train_cfg.get("merge_and_save", False)) if merge_and_save is None else merge_and_save
    )
    merged_dir: Path | None = None
    if should_merge and not smoke_test:
        from peft import AutoPeftModelForCausalLM

        del trainer
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        merged_dir = paths.output_dir / "merged"
        peft_model = AutoPeftModelForCausalLM.from_pretrained(
            str(adapter_dir),
            torch_dtype=compute_dtype,
            device_map="auto",
        )
        merged_model = peft_model.merge_and_unload()
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))

    summary: dict[str, Any] = {
        "base_model_id": base_model_id,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "smoke_test": smoke_test,
        "train_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if merged_dir is not None else None,
    }
    (paths.output_dir / "train_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zugzwang Stage 1 QLoRA SFT.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--no-merge", action="store_true")
    # Tolerate extra SageMaker/MLflow hyperparameters cleanly
    args, _unknown = parser.parse_known_args()

    cfg = load_sft_config(args.config)
    paths = resolve_training_paths(
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
    )
    summary = run_sft_training(
        cfg,
        paths,
        smoke_test=args.smoke_test,
        max_steps=args.max_steps,
        merge_and_save=(False if args.no_merge else None),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
