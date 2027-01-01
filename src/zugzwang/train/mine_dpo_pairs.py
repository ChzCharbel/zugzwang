"""Mine on-policy Stockfish-verified DPO preference pairs from Stage 1 SFT (EXP-03)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from zugzwang.board import BoardRepresentation, format_board_prompt
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.benchmark import SYSTEM_PROMPT, OpenAICompatibleClient, load_puzzles_jsonl
from zugzwang.eval.reward import (
    MoveEvaluator,
    RewardBreakdown,
    StockfishOracle,
    resolve_stockfish_path,
    score_response,
)


def classify_rejected_type(breakdown: RewardBreakdown) -> str:
    """Categorize why a sampled candidate was rejected for error-targeted analysis."""
    if breakdown.r_schema < 1.0:
        return "invalid_json"
    if not breakdown.best_move_legal:
        return "illegal_move"
    if breakdown.cpl is not None and breakdown.cpl > 150.0:
        return "high_cpl_blunder"
    return "suboptimal"


def select_preference_pair(
    puzzle: PuzzleRecord,
    ground_truth_json: str,
    sampled_outputs: Sequence[str],
    *,
    evaluator: MoveEvaluator | None,
    representation: BoardRepresentation = "fen_plus_ascii",
    min_reward_margin: float = 0.25,
    on_policy_chosen_threshold: float = 0.90,
) -> dict[str, Any] | None:
    """Build one (prompt, chosen, rejected) DPO preference pair using Stockfish rewards.

    Strategy:
      - Score every sampled completion with our deterministic multi-objective oracle.
      - Prefer a genuine high-reward on-policy completion (>= 0.90) as `chosen`; otherwise
        anchor `chosen` to the verified Stockfish ground-truth JSON (reward = 1.0).
      - Select the hardest informative negative as `rejected` (preferring valid-JSON illegal
        moves or high-CPL blunders with reward margin >= `min_reward_margin`).
    """
    scored: list[tuple[str, RewardBreakdown]] = [
        (raw, score_response(raw, puzzle, evaluator=evaluator)) for raw in sampled_outputs
    ]
    if not scored:
        return None

    best_raw, best_bd = max(scored, key=lambda item: item[1].r_total)
    if best_bd.r_total >= on_policy_chosen_threshold and best_bd.best_move_legal:
        chosen_text = best_raw.strip()
        chosen_reward = best_bd.r_total
        chosen_source = "on_policy"
    else:
        chosen_text = ground_truth_json.strip()
        chosen_reward = 1.0
        chosen_source = "ground_truth"

    # Candidate negatives meeting the minimum reward margin
    negatives = [
        (raw.strip(), bd)
        for raw, bd in scored
        if (chosen_reward - bd.r_total) >= min_reward_margin and raw.strip() != chosen_text
    ]
    if not negatives:
        return None

    # Prioritize valid-JSON hard negatives (illegal moves & blunders) over malformed JSON
    def _neg_priority(item: tuple[str, RewardBreakdown]) -> tuple[int, float]:
        _, bd = item
        valid_json_rank = 0 if bd.r_schema >= 1.0 else 1
        return (valid_json_rank, bd.r_total)

    rejected_text, rejected_bd = min(negatives, key=_neg_priority)
    user_prompt = format_board_prompt(puzzle.puzzle_fen, representation=representation)

    return {
        "puzzle_id": puzzle.puzzle_id,
        "elo_band": puzzle.elo_band,
        "zobrist_hash": puzzle.zobrist_hash,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "chosen": [{"role": "assistant", "content": chosen_text}],
        "rejected": [{"role": "assistant", "content": rejected_text}],
        "chosen_source": chosen_source,
        "chosen_reward": round(chosen_reward, 4),
        "rejected_reward": round(rejected_bd.r_total, 4),
        "reward_margin": round(chosen_reward - rejected_bd.r_total, 4),
        "rejected_type": classify_rejected_type(rejected_bd),
    }


def select_stratified_puzzles(
    puzzles: Sequence[PuzzleRecord],
    total_count: int,
    *,
    seed: int = 42,
) -> list[PuzzleRecord]:
    """Deterministically select a balanced subset across all Elo bands."""
    if total_count >= len(puzzles):
        return list(puzzles)

    rng = random.Random(seed)
    by_band: dict[str, list[PuzzleRecord]] = defaultdict(list)
    for puzzle in puzzles:
        by_band[puzzle.elo_band].append(puzzle)

    bands = sorted(by_band.keys())
    for band in bands:
        by_band[band].sort(key=lambda p: p.puzzle_id)
        rng.shuffle(by_band[band])

    per_band = total_count // max(1, len(bands))
    remainder = total_count % max(1, len(bands))
    selected: list[PuzzleRecord] = []
    for idx, band in enumerate(bands):
        take = per_band + (1 if idx < remainder else 0)
        selected.extend(by_band[band][:take])

    rng.shuffle(selected)
    return selected


def _load_sft_targets(sft_jsonl: Path) -> dict[str, str]:
    targets: dict[str, str] = {}
    with sft_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            targets[str(row["puzzle_id"])] = str(row["messages"][2]["content"])
    return targets


def _load_sample_cache(cache_path: Path | None) -> dict[str, list[str]]:
    cached: dict[str, list[str]] = {}
    if cache_path is None or not cache_path.is_file():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            cached[str(row["puzzle_id"])] = [str(s) for s in row["samples"]]
    return cached


def _append_sample_cache(cache_path: Path | None, puzzle_id: str, samples: list[str]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"puzzle_id": puzzle_id, "samples": samples}) + "\n")
        fh.flush()


def mine_dpo_split(
    *,
    puzzles_path: Path,
    sft_path: Path,
    output_path: Path,
    cache_path: Path | None,
    base_url: str,
    model_id: str,
    target_puzzles: int,
    samples_per_puzzle: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    representation: BoardRepresentation,
    min_reward_margin: float,
    on_policy_chosen_threshold: float,
    stockfish_path: str,
    stockfish_depth: int,
    stockfish_nodes: int,
    mate_score_cp: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample K completions per puzzle with local llama-server and score via Stockfish."""
    all_puzzles = load_puzzles_jsonl(puzzles_path)
    sft_targets = _load_sft_targets(sft_path)
    eligible = [p for p in all_puzzles if p.puzzle_id in sft_targets]
    selected = select_stratified_puzzles(eligible, target_puzzles, seed=seed)

    cached_samples = _load_sample_cache(cache_path)
    pending = [p for p in selected if p.puzzle_id not in cached_samples]

    if pending:
        client = OpenAICompatibleClient(
            base_url=base_url,
            model=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=120.0,
        )

        def _sample_one(puzzle: PuzzleRecord) -> tuple[str, list[str]]:
            user_prompt = format_board_prompt(puzzle.puzzle_fen, representation=representation)
            outs: list[str] = []
            for _ in range(samples_per_puzzle):
                raw, _ = client.predict(SYSTEM_PROMPT, user_prompt)
                outs.append(raw)
            return puzzle.puzzle_id, outs

        done_count = len(selected) - len(pending)
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = [pool.submit(_sample_one, p) for p in pending]
            for fut in as_completed(futures):
                pid, samples = fut.result()
                cached_samples[pid] = samples
                _append_sample_cache(cache_path, pid, samples)
                done_count += 1
                if done_count % 50 == 0 or done_count == len(selected):
                    print(
                        f"[{output_path.name}] sampled {done_count}/{len(selected)} puzzles",
                        flush=True,
                    )

    resolved_sf = resolve_stockfish_path(stockfish_path) or stockfish_path
    pairs: list[dict[str, Any]] = []
    rejected_types: Counter[str] = Counter()
    chosen_sources: Counter[str] = Counter()
    elo_counts: Counter[str] = Counter()

    with StockfishOracle(
        stockfish_path=resolved_sf,
        depth=stockfish_depth,
        nodes=stockfish_nodes,
        threads=1,
        hash_mb=64,
        mate_score_cp=mate_score_cp,
    ) as oracle:
        for idx, puzzle in enumerate(selected, start=1):
            pair = select_preference_pair(
                puzzle,
                sft_targets[puzzle.puzzle_id],
                cached_samples[puzzle.puzzle_id],
                evaluator=oracle,
                representation=representation,
                min_reward_margin=min_reward_margin,
                on_policy_chosen_threshold=on_policy_chosen_threshold,
            )
            if pair is not None:
                pairs.append(pair)
                rejected_types[str(pair["rejected_type"])] += 1
                chosen_sources[str(pair["chosen_source"])] += 1
                elo_counts[str(pair["elo_band"])] += 1
            if idx % 200 == 0 or idx == len(selected):
                print(
                    f"[{output_path.name}] scored {idx}/{len(selected)} | pairs={len(pairs)}",
                    flush=True,
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with output_path.open("wb") as fh:
        for pair in pairs:
            line = (json.dumps(pair, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            hasher.update(line)

    avg_margin = sum(float(p["reward_margin"]) for p in pairs) / len(pairs) if pairs else 0.0
    return {
        "output_path": str(output_path),
        "puzzles_scanned": len(selected),
        "pairs_kept": len(pairs),
        "yield_rate": round(len(pairs) / max(1, len(selected)), 4),
        "avg_reward_margin": round(avg_margin, 4),
        "sha256": hasher.hexdigest(),
        "rejected_type_distribution": dict(sorted(rejected_types.items())),
        "chosen_source_distribution": dict(sorted(chosen_sources.items())),
        "elo_distribution": dict(sorted(elo_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Stockfish-verified DPO preference pairs.")
    parser.add_argument("--config", type=Path, default=Path("configs/dpo.yaml"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    parser.add_argument("--model", default="zugzwang-exp03-sft-q4_k_m")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-puzzles", type=int, default=None)
    parser.add_argument("--val-puzzles", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mine_cfg = cfg["mining"]
    representation: BoardRepresentation = cfg["model"]["representation"]
    seed = int(cfg["seed"])

    train_n = args.train_puzzles or int(mine_cfg["train_puzzles"])
    val_n = args.val_puzzles or int(mine_cfg["val_puzzles"])
    concurrency = args.concurrency or int(mine_cfg["concurrency"])

    val_info = mine_dpo_split(
        puzzles_path=args.data_dir / "val.jsonl",
        sft_path=args.data_dir / "val_sft.jsonl",
        output_path=args.data_dir / "val_dpo.jsonl",
        cache_path=args.data_dir / "dpo_val_samples.cache.jsonl",
        base_url=args.base_url,
        model_id=args.model,
        target_puzzles=val_n,
        samples_per_puzzle=int(mine_cfg["samples_per_puzzle"]),
        temperature=float(mine_cfg["temperature"]),
        max_tokens=int(mine_cfg["max_tokens"]),
        concurrency=concurrency,
        representation=representation,
        min_reward_margin=float(mine_cfg["min_reward_margin"]),
        on_policy_chosen_threshold=float(mine_cfg["on_policy_chosen_threshold"]),
        stockfish_path=str(mine_cfg["stockfish_path"]),
        stockfish_depth=int(mine_cfg["stockfish_depth"]),
        stockfish_nodes=int(mine_cfg["stockfish_nodes"]),
        mate_score_cp=int(mine_cfg["mate_score_cp"]),
        seed=seed,
    )
    train_info = mine_dpo_split(
        puzzles_path=args.data_dir / "train.jsonl",
        sft_path=args.data_dir / "train_sft.jsonl",
        output_path=args.data_dir / "train_dpo.jsonl",
        cache_path=args.data_dir / "dpo_train_samples.cache.jsonl",
        base_url=args.base_url,
        model_id=args.model,
        target_puzzles=train_n,
        samples_per_puzzle=int(mine_cfg["samples_per_puzzle"]),
        temperature=float(mine_cfg["temperature"]),
        max_tokens=int(mine_cfg["max_tokens"]),
        concurrency=concurrency,
        representation=representation,
        min_reward_margin=float(mine_cfg["min_reward_margin"]),
        on_policy_chosen_threshold=float(mine_cfg["on_policy_chosen_threshold"]),
        stockfish_path=str(mine_cfg["stockfish_path"]),
        stockfish_depth=int(mine_cfg["stockfish_depth"]),
        stockfish_nodes=int(mine_cfg["stockfish_nodes"]),
        mate_score_cp=int(mine_cfg["mate_score_cp"]),
        seed=seed,
    )

    manifest = {
        "config_path": str(args.config),
        "model_id": args.model,
        "representation": representation,
        "splits": {"train_dpo": train_info, "val_dpo": val_info},
    }
    (args.data_dir / "dpo_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
