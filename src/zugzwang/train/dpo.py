"""Portable Stage 2A QLoRA DPO trainer (local & Amazon SageMaker ml.g5.xlarge)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from zugzwang.train.sft import find_latest_checkpoint


@dataclass(frozen=True)
class DpoPaths:
    """Resolved DPO train/val/base_model/output paths across local and SageMaker runs."""

    train_file: Path
    val_file: Path
    base_model: str
    output_dir: Path


def load_dpo_config(config_path: Path) -> dict[str, Any]:
    """Load and validate required sections of configs/dpo.yaml."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for section in ("model", "qlora", "training"):
        if section not in cfg:
            raise ValueError(f"Missing required section '{section}' in {config_path}")
    return cfg


def resolve_base_model_dir(candidate: Path, extract_root: Path) -> str:
    """Resolve a merged Hugging Face directory, extracting model.tar.gz if delivered by S3."""
    if (candidate / "config.json").is_file():
        return str(candidate)
    if (candidate / "merged" / "config.json").is_file():
        return str(candidate / "merged")

    tar_path = candidate if candidate.is_file() and candidate.name.endswith(".tar.gz") else None
    if tar_path is None and candidate.is_dir():
        maybe_tar = candidate / "model.tar.gz"
        if maybe_tar.is_file():
            tar_path = maybe_tar

    if tar_path is not None:
        extract_root.mkdir(parents=True, exist_ok=True)
        merged_dir = extract_root / "merged"
        if not (merged_dir / "config.json").is_file():
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=extract_root)
        if (merged_dir / "config.json").is_file():
            return str(merged_dir)
        if (extract_root / "config.json").is_file():
            return str(extract_root)

    return str(candidate)


def resolve_dpo_paths(
    cfg: dict[str, Any],
    *,
    train_file: Path | None = None,
    val_file: Path | None = None,
    base_model: str | None = None,
    output_dir: Path | None = None,
) -> DpoPaths:
    """Resolve DPO I/O paths, preferring CLI args then SageMaker SM_* environment channels."""
    sm_train = os.getenv("SM_CHANNEL_TRAIN")
    sm_val = os.getenv("SM_CHANNEL_VAL")
    sm_base = os.getenv("SM_CHANNEL_BASE_MODEL")
    sm_model = os.getenv("SM_MODEL_DIR")

    resolved_train = (
        train_file
        if train_file is not None
        else (
            Path(sm_train) / "train_dpo.jsonl"
            if sm_train
            else Path("data/processed/train_dpo.jsonl")
        )
    )
    resolved_val = (
        val_file
        if val_file is not None
        else (Path(sm_val) / "val_dpo.jsonl" if sm_val else Path("data/processed/val_dpo.jsonl"))
    )
    resolved_out = (
        output_dir
        if output_dir is not None
        else (Path(sm_model) if sm_model else Path("outputs/dpo"))
    )

    if base_model is not None:
        resolved_base = base_model
    elif sm_base:
        resolved_base = resolve_base_model_dir(
            Path(sm_base),
            Path("/tmp/zugzwang_base_model"),
        )
    else:
        resolved_base = str(cfg["model"]["base_model_id"])

    return DpoPaths(
        train_file=resolved_train,
        val_file=resolved_val,
        base_model=resolved_base,
        output_dir=resolved_out,
    )


def load_dpo_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load TRL-compatible conversational DPO rows (prompt, chosen, rejected)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            for key in ("prompt", "chosen", "rejected"):
                if key not in item or not isinstance(item[key], list) or not item[key]:
                    raise ValueError(f"Malformed DPO record missing non-empty '{key}' in {path}")
            rows.append(
                {
                    "prompt": item["prompt"],
                    "chosen": item["chosen"],
                    "rejected": item["rejected"],
                }
            )
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No DPO preference pairs found in {path}")
    return rows


def run_dpo_training(
    cfg: dict[str, Any],
    paths: DpoPaths,
    *,
    smoke_test: bool = False,
    max_steps: int = -1,
    merge_and_save: bool | None = None,
) -> dict[str, Any]:
    """Execute Stage 2A QLoRA DPO starting from Stage 1 SFT merged weights."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    model_cfg = cfg["model"]
    qlora_cfg = cfg["qlora"]
    train_cfg = cfg["training"]
    seed = int(cfg.get("seed", 42))

    train_rows = load_dpo_jsonl(paths.train_file, limit=(16 if smoke_test else None))
    val_rows = load_dpo_jsonl(paths.val_file, limit=(8 if smoke_test else None))
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    tokenizer = AutoTokenizer.from_pretrained(paths.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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
        paths.base_model,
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

    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "beta": float(train_cfg["beta"]),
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

    sig = inspect.signature(DPOConfig.__init__)
    if "max_length" in sig.parameters:
        dpo_kwargs["max_length"] = int(model_cfg["max_length"])
    if "max_prompt_length" in sig.parameters:
        dpo_kwargs["max_prompt_length"] = int(model_cfg["max_prompt_length"])

    training_args = DPOConfig(**dpo_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "ref_model": None,  # PEFT implicit reference (zero duplicate VRAM!)
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_config,
    }
    trainer_sig = inspect.signature(DPOTrainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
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
        "base_model": paths.base_model,
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "smoke_test": smoke_test,
        "train_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if merged_dir is not None else None,
    }
    (paths.output_dir / "dpo_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zugzwang Stage 2A QLoRA DPO.")
    parser.add_argument("--config", type=Path, default=Path("configs/dpo.yaml"))
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--no-merge", action="store_true")
    args, _unknown = parser.parse_known_args()

    cfg = load_dpo_config(args.config)
    paths = resolve_dpo_paths(
        cfg,
        train_file=args.train_file,
        val_file=args.val_file,
        base_model=args.base_model,
        output_dir=args.output_dir,
    )
    summary = run_dpo_training(
        cfg,
        paths,
        smoke_test=args.smoke_test,
        max_steps=args.max_steps,
        merge_and_save=(False if args.no_merge else None),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
