"""Portable Stage 2B Online Stockfish-Verified GRPO trainer (local & AWS SageMaker)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import yaml

from zugzwang.board import BoardRepresentation, format_board_prompt
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.benchmark import SYSTEM_PROMPT
from zugzwang.eval.reward import (
    MoveEvaluator,
    RewardBreakdown,
    RewardWeights,
    StockfishOracle,
    resolve_stockfish_path,
    score_response,
)
from zugzwang.train.dpo import resolve_base_model_dir
from zugzwang.train.sft import find_latest_checkpoint


@dataclass(frozen=True)
class GrpoPaths:
    """Resolved GRPO train/val/base_model/output paths across local and SageMaker runs."""

    train_file: Path
    val_file: Path
    base_model: str
    output_dir: Path


def load_grpo_config(config_path: Path) -> dict[str, Any]:
    """Load and validate required sections of configs/grpo.yaml."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for section in ("model", "oracle", "reward", "qlora", "training"):
        if section not in cfg:
            raise ValueError(f"Missing required section '{section}' in {config_path}")
    return cfg


def resolve_grpo_paths(
    cfg: dict[str, Any],
    *,
    train_file: Path | None = None,
    val_file: Path | None = None,
    base_model: str | None = None,
    output_dir: Path | None = None,
) -> GrpoPaths:
    """Resolve GRPO I/O paths, preferring CLI args then SageMaker SM_* environment channels."""
    sm_train = os.getenv("SM_CHANNEL_TRAIN")
    sm_val = os.getenv("SM_CHANNEL_VAL")
    sm_base = os.getenv("SM_CHANNEL_BASE_MODEL")
    sm_model = os.getenv("SM_MODEL_DIR")

    resolved_train = (
        train_file
        if train_file is not None
        else (Path(sm_train) / "train.jsonl" if sm_train else Path("data/processed/train.jsonl"))
    )
    resolved_val = (
        val_file
        if val_file is not None
        else (Path(sm_val) / "val.jsonl" if sm_val else Path("data/processed/val.jsonl"))
    )
    resolved_out = (
        output_dir
        if output_dir is not None
        else (Path(sm_model) if sm_model else Path("outputs/grpo"))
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

    return GrpoPaths(
        train_file=resolved_train,
        val_file=resolved_val,
        base_model=resolved_base,
        output_dir=resolved_out,
    )


def load_grpo_prompts(
    path: Path,
    *,
    representation: BoardRepresentation = "fen_plus_ascii",
    limit: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build TRL GRPOTrainer prompt rows with puzzle verification metadata."""
    records: list[PuzzleRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(PuzzleRecord.model_validate_json(stripped))

    if not records:
        raise ValueError(f"No puzzle records found in {path}")

    rng = random.Random(seed)
    rng.shuffle(records)
    if limit is not None:
        records = records[:limit]

    rows: list[dict[str, Any]] = []
    for rec in records:
        user_prompt = format_board_prompt(rec.puzzle_fen, representation=representation)
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "puzzle_id": rec.puzzle_id,
                "puzzle_fen": rec.puzzle_fen,
                "setup_move": rec.setup_move,
                "best_move": rec.best_move,
                "principal_variation": list(rec.principal_variation),
                "rating": rec.rating,
                "elo_band": rec.elo_band,
                "tactical_motifs": list(rec.tactical_motifs),
                "zobrist_hash": rec.zobrist_hash,
            }
        )
    return rows


def extract_completion_text(completion: Any) -> str:
    """Normalize a TRL completion (string or conversational message list) into raw text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, Sequence) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return ""


class CachedMoveEvaluator:
    """Caching wrapper around StockfishOracle to halve engine calls across GRPO rollouts."""

    def __init__(self, inner: MoveEvaluator, *, max_entries: int = 16_384) -> None:
        self._inner = inner
        self._max_entries = max_entries
        self._opt_cp_cache: dict[tuple[str, str], int] = {}
        self._cpl_cache: dict[tuple[str, str, str], float] = {}

    def compute_cpl(
        self,
        board: chess.Board,
        optimal_move_uci: str,
        candidate_move_uci: str,
    ) -> float:
        if candidate_move_uci == optimal_move_uci:
            return 0.0
        fen = board.fen()
        cpl_key = (fen, optimal_move_uci, candidate_move_uci)
        if cpl_key in self._cpl_cache:
            return self._cpl_cache[cpl_key]

        if isinstance(self._inner, StockfishOracle):
            opt_key = (fen, optimal_move_uci)
            if opt_key not in self._opt_cp_cache:
                if len(self._opt_cp_cache) >= self._max_entries:
                    self._opt_cp_cache.clear()
                self._opt_cp_cache[opt_key] = self._inner.evaluate_move_cp(board, optimal_move_uci)
            opt_cp = self._opt_cp_cache[opt_key]
            cand_cp = self._inner.evaluate_move_cp(board, candidate_move_uci)
            cpl = float(max(0, opt_cp - cand_cp))
        else:
            cpl = float(self._inner.compute_cpl(board, optimal_move_uci, candidate_move_uci))

        if len(self._cpl_cache) >= self._max_entries:
            self._cpl_cache.clear()
        self._cpl_cache[cpl_key] = cpl
        return cpl


class VerifiableChessRewardSuite:
    """Deterministic multi-objective reward suite with batch memoization for TRL GRPOTrainer.

    Evaluates each batch once via `score_response()` (strict anti-reward-hacking gates)
    and exposes individual component functions for clean per-metric TRL telemetry.
    """

    def __init__(
        self,
        *,
        evaluator: MoveEvaluator | None,
        weights: RewardWeights,
        blunder_cpl_cutoff: float = 150.0,
        cpl_decay_scale: float = 100.0,
    ) -> None:
        self.evaluator = CachedMoveEvaluator(evaluator) if evaluator is not None else None
        self.weights = weights
        self.blunder_cpl_cutoff = blunder_cpl_cutoff
        self.cpl_decay_scale = cpl_decay_scale
        self._last_batch_key: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self._last_breakdowns: list[RewardBreakdown] = []

    def score_batch(
        self,
        completions: Sequence[Any],
        **kwargs: Any,
    ) -> list[RewardBreakdown]:
        texts = tuple(extract_completion_text(c) for c in completions)
        puzzle_ids = tuple(str(pid) for pid in kwargs["puzzle_id"])
        batch_key = (puzzle_ids, texts)
        if batch_key == self._last_batch_key:
            return self._last_breakdowns

        fens = kwargs["puzzle_fen"]
        setup_moves = kwargs["setup_move"]
        best_moves = kwargs["best_move"]
        pvs = kwargs["principal_variation"]
        ratings = kwargs["rating"]
        elo_bands = kwargs["elo_band"]
        motifs_list = kwargs["tactical_motifs"]
        zobrists = kwargs["zobrist_hash"]

        breakdowns: list[RewardBreakdown] = []
        for i, raw_text in enumerate(texts):
            puzzle = PuzzleRecord(
                puzzle_id=puzzle_ids[i],
                puzzle_fen=str(fens[i]),
                setup_move=str(setup_moves[i]),
                best_move=str(best_moves[i]),
                principal_variation=list(pvs[i]),
                rating=int(ratings[i]),
                elo_band=str(elo_bands[i]),
                tactical_motifs=list(motifs_list[i]),
                zobrist_hash=str(zobrists[i]),
            )
            breakdowns.append(
                score_response(
                    raw_text,
                    puzzle,
                    evaluator=self.evaluator,
                    weights=self.weights,
                    blunder_cpl_cutoff=self.blunder_cpl_cutoff,
                    cpl_decay_scale=self.cpl_decay_scale,
                )
            )

        self._last_batch_key = batch_key
        self._last_breakdowns = breakdowns
        return breakdowns

    def reward_schema(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [
            self.weights.schema_weight * b.r_schema
            for b in self.score_batch(completions, **kwargs)
        ]

    def reward_legal(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [self.weights.legal * b.r_legal for b in self.score_batch(completions, **kwargs)]

    def reward_tactics(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [
            self.weights.tactics * b.r_tactics for b in self.score_batch(completions, **kwargs)
        ]

    def reward_motifs(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [
            self.weights.motifs * b.r_motifs for b in self.score_batch(completions, **kwargs)
        ]

    def reward_total(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [b.r_total for b in self.score_batch(completions, **kwargs)]


def run_grpo_training(
    cfg: dict[str, Any],
    paths: GrpoPaths,
    *,
    smoke_test: bool = False,
    max_steps: int = -1,
    merge_and_save: bool | None = None,
) -> dict[str, Any]:
    """Execute Stage 2B Online Stockfish-Verified GRPO starting from Stage 1 SFT weights."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    model_cfg = cfg["model"]
    oracle_cfg = cfg["oracle"]
    reward_cfg = cfg["reward"]
    qlora_cfg = cfg["qlora"]
    train_cfg = cfg["training"]
    seed = int(cfg.get("seed", 42))

    representation: BoardRepresentation = model_cfg.get("representation", "fen_plus_ascii")
    train_rows = load_grpo_prompts(
        paths.train_file,
        representation=representation,
        limit=(16 if smoke_test else None),
        seed=seed,
    )
    train_ds = Dataset.from_list(train_rows)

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

    resolved_sf = resolve_stockfish_path(str(oracle_cfg.get("stockfish_path", "stockfish")))
    require_sf = bool(oracle_cfg.get("require_stockfish", True))
    if resolved_sf is None and require_sf:
        raise FileNotFoundError(
            "Stockfish binary not found (set STOCKFISH_PATH or install stockfish)."
        )

    oracle: StockfishOracle | None = None
    stockfish_version = "disabled"
    if resolved_sf is not None:
        oracle = StockfishOracle(
            stockfish_path=resolved_sf,
            depth=int(oracle_cfg.get("depth", 10)),
            nodes=int(oracle_cfg.get("nodes", 25_000)),
            threads=int(oracle_cfg.get("threads", 1)),
            hash_mb=int(oracle_cfg.get("hash_mb", 64)),
            mate_score_cp=int(oracle_cfg.get("mate_score_cp", 1000)),
        )
        oracle.__enter__()
        stockfish_version = oracle.engine_name

    try:
        weights = RewardWeights.model_validate(reward_cfg["weights"])
        suite = VerifiableChessRewardSuite(
            evaluator=oracle,
            weights=weights,
            blunder_cpl_cutoff=float(reward_cfg.get("blunder_cpl_cutoff", 150.0)),
            cpl_decay_scale=float(reward_cfg.get("cpl_decay_scale", 100.0)),
        )

        paths.output_dir.mkdir(parents=True, exist_ok=True)
        sm_checkpoint_dir = Path("/opt/ml/checkpoints")
        checkpoint_dir = (
            sm_checkpoint_dir if sm_checkpoint_dir.is_dir() else (paths.output_dir / "checkpoints")
        )

        num_generations = 2 if smoke_test else int(train_cfg["num_generations"])
        batch_size = (
            num_generations if smoke_test else int(train_cfg["per_device_train_batch_size"])
        )
        grad_accum = 1 if smoke_test else int(train_cfg["gradient_accumulation_steps"])
        if max_steps > 0:
            effective_max_steps = max_steps
        elif smoke_test:
            effective_max_steps = 2
        else:
            effective_max_steps = int(train_cfg["max_steps"])
        use_bf16 = (
            bool(train_cfg["bf16"]) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        )

        sig = inspect.signature(GRPOConfig.__init__)
        # Each reward_* function returns its pre-weighted ML-SRS §4.2 contribution (w_i * r_i),
        # so their sum equals R_total across all TRL versions while logging each component cleanly.
        reward_funcs: list[Any] = [
            suite.reward_schema,
            suite.reward_legal,
            suite.reward_tactics,
            suite.reward_motifs,
        ]

        grpo_kwargs: dict[str, Any] = {
            "output_dir": str(checkpoint_dir),
            "num_train_epochs": 1 if smoke_test else float(train_cfg["num_train_epochs"]),
            "max_steps": effective_max_steps,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "num_generations": num_generations,
            "learning_rate": float(train_cfg["learning_rate"]),
            "warmup_ratio": float(train_cfg["warmup_ratio"]),
            "weight_decay": float(train_cfg["weight_decay"]),
            "lr_scheduler_type": str(train_cfg["lr_scheduler_type"]),
            "max_grad_norm": float(train_cfg.get("max_grad_norm", 0.5)),
            "bf16": use_bf16,
            "fp16": (not use_bf16) and torch.cuda.is_available(),
            "gradient_checkpointing": bool(train_cfg["gradient_checkpointing"]),
            "optim": str(train_cfg["optim"]),
            "logging_steps": 1 if smoke_test else int(train_cfg["logging_steps"]),
            "save_strategy": "steps",
            "save_steps": 2 if smoke_test else int(train_cfg["save_steps"]),
            "save_total_limit": int(train_cfg["save_total_limit"]),
            "seed": seed,
            "report_to": "none",
        }

        optional_args: dict[str, Any] = {
            "beta": float(train_cfg["beta"]),
            "temperature": float(train_cfg.get("temperature", 0.85)),
            "top_p": float(train_cfg.get("top_p", 0.95)),
            "max_prompt_length": int(model_cfg["max_prompt_length"]),
            "max_completion_length": 96 if smoke_test else int(model_cfg["max_completion_length"]),
            "use_vllm": False,
            "log_completions": False,
        }

        for key, value in optional_args.items():
            if key in sig.parameters:
                grpo_kwargs[key] = value

        training_args = GRPOConfig(**grpo_kwargs)

        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "reward_funcs": reward_funcs,
            "args": training_args,
            "train_dataset": train_ds,
            "peft_config": peft_config,
        }
        trainer_sig = inspect.signature(GRPOTrainer.__init__)
        if "processing_class" in trainer_sig.parameters:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer

        trainer = GRPOTrainer(**trainer_kwargs)
        resume_ckpt = None if smoke_test else find_latest_checkpoint(checkpoint_dir)
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

        adapter_dir = paths.output_dir / "adapter"
        trainer.model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        should_merge = (
            bool(train_cfg.get("merge_and_save", False))
            if merge_and_save is None
            else merge_and_save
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
            "stockfish_version": stockfish_version,
            "train_prompts": len(train_rows),
            "num_generations": num_generations,
            "max_steps": effective_max_steps,
            "beta": float(train_cfg["beta"]),
            "smoke_test": smoke_test,
            "train_metrics": dict(train_result.metrics),
            "adapter_dir": str(adapter_dir),
            "merged_dir": str(merged_dir) if merged_dir is not None else None,
        }
        (paths.output_dir / "grpo_metrics.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        return summary
    finally:
        if oracle is not None:
            oracle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zugzwang Stage 2B Online Stockfish GRPO.")
    parser.add_argument("--config", type=Path, default=Path("configs/grpo.yaml"))
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--no-merge", action="store_true")
    args, _unknown = parser.parse_known_args()

    cfg = load_grpo_config(args.config)
    paths = resolve_grpo_paths(
        cfg,
        train_file=args.train_file,
        val_file=args.val_file,
        base_model=args.base_model,
        output_dir=args.output_dir,
    )
    summary = run_grpo_training(
        cfg,
        paths,
        smoke_test=args.smoke_test,
        max_steps=args.max_steps,
        merge_and_save=(False if args.no_merge else None),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
