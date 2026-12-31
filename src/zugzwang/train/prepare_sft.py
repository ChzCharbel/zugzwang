"""Build grounded, Stockfish-verified Stage 1 SFT datasets (ML-SRS §3.3 & §5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import yaml

from zugzwang.board import BoardRepresentation, check_pv_legality, format_board_prompt, parse_fen
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.benchmark import SYSTEM_PROMPT, load_puzzles_jsonl
from zugzwang.eval.reward import StockfishOracle, resolve_stockfish_path
from zugzwang.schema import EvalBucket, TacticalAnalysis

MOTIF_LABELS: dict[str, str] = {
    "advantage": "decisive positional advantage",
    "attraction": "piece attraction",
    "backRankMate": "back-rank mate",
    "clearance": "line clearance",
    "crushing": "crushing tactical blow",
    "defensiveMove": "key defensive resource",
    "deflection": "deflection",
    "discoveredAttack": "discovered attack",
    "doubleCheck": "double check",
    "endgame": "endgame technique",
    "exposedKing": "exposed-king attack",
    "fork": "tactical fork",
    "hangingPiece": "undefended piece capture",
    "interference": "line interference",
    "intermezzo": "zwischenzug intermezzo",
    "kingsideAttack": "kingside attack",
    "mateIn1": "mate in one",
    "mateIn2": "forced mate in two",
    "mateIn3": "forced mate in three",
    "pin": "tactical pin",
    "promotion": "pawn promotion",
    "queensideAttack": "queenside attack",
    "quietMove": "quiet forcing move",
    "sacrifice": "tactical sacrifice",
    "skewer": "skewer",
    "smotheredMate": "smothered mate",
    "trappedPiece": "trapped piece",
    "underPromotion": "underpromotion",
    "xRayAttack": "x-ray attack",
    "zugzwang": "zugzwang",
}

PIECE_NAMES: dict[int, str] = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}


def cp_to_eval_bucket(cp_white_pov: int) -> EvalBucket:
    """Map White-perspective centipawn evaluation to the 5-class EvalBucket enum."""
    if cp_white_pov >= 250:
        return EvalBucket.WINNING_WHITE
    if cp_white_pov >= 75:
        return EvalBucket.ADVANTAGE_WHITE
    if cp_white_pov > -75:
        return EvalBucket.EQUAL
    if cp_white_pov > -250:
        return EvalBucket.ADVANTAGE_BLACK
    return EvalBucket.WINNING_BLACK


def _format_motif_phrase(motifs: Sequence[str]) -> str:
    chosen = [MOTIF_LABELS.get(m, m) for m in motifs[:2]]
    if len(chosen) == 1:
        return chosen[0]
    return f"{chosen[0]} and {chosen[1]}"


def generate_factual_explanation(
    board: chess.Board,
    best_move_uci: str,
    principal_variation: Sequence[str],
    motifs: Sequence[str],
    seed_key: str,
) -> str:
    """Generate a 100% board-grounded tactical explanation using python-chess facts."""
    move = chess.Move.from_uci(best_move_uci)
    san = board.san(move)
    is_capture = board.is_capture(move)
    captured_piece = board.piece_at(move.to_square)
    captured_name = (
        PIECE_NAMES[captured_piece.piece_type]
        if captured_piece is not None
        else ("pawn" if board.is_en_passant(move) else None)
    )
    promo_name = PIECE_NAMES[move.promotion] if move.promotion is not None else None

    sim = board.copy(stack=False)
    sim.push(move)
    is_mate = sim.is_checkmate()
    is_check = sim.is_check()

    pv_sans: list[str] = []
    for uci_mv in principal_variation[1:3]:
        next_mv = chess.Move.from_uci(uci_mv)
        if next_mv not in sim.legal_moves:
            break
        pv_sans.append(sim.san(next_mv))
        sim.push(next_mv)

    motif_phrase = _format_motif_phrase(motifs)
    side = "White" if board.turn == chess.WHITE else "Black"

    if is_mate:
        action = f"delivers immediate checkmate with {san} ({best_move_uci})"
    elif promo_name is not None:
        action = f"promotes to a {promo_name} with {san} ({best_move_uci})"
    elif is_capture and captured_name is not None:
        check_tag = " with check" if is_check else ""
        action = f"captures the {captured_name} via {san} ({best_move_uci}){check_tag}"
    elif is_check:
        action = f"gives forcing check with {san} ({best_move_uci})"
    else:
        action = f"plays {san} ({best_move_uci})"

    continuation = ""
    if len(pv_sans) == 2:
        continuation = f" After {pv_sans[0]}, {pv_sans[1]} keeps decisive control."
    elif len(pv_sans) == 1:
        continuation = f" This forces {pv_sans[0]} under heavy pressure."

    variant = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16) % 3
    if variant == 0:
        text = f"{side} {action}, executing a {motif_phrase}.{continuation}"
    elif variant == 1:
        text = (
            f"Playing {san} ({best_move_uci}) exploits a {motif_phrase}; "
            f"{side} {action}.{continuation}"
        )
        if len(text) > 290:
            text = f"{side} {action}, leveraging {motif_phrase}.{continuation}"
    else:
        text = f"Best tactic: {side} {action} based on {motif_phrase}.{continuation}"

    text = " ".join(text.split())
    if len(text) > 295:
        text = text[:292].rstrip(" ,;:") + "."
    return text


def build_sft_example(
    puzzle: PuzzleRecord,
    eval_bucket: EvalBucket,
    representation: BoardRepresentation = "fen_plus_ascii",
) -> dict[str, object]:
    """Build and strictly validate one Stage 1 chat-format SFT training record."""
    board = parse_fen(puzzle.puzzle_fen)
    best_legal, legal_pv, total_pv = check_pv_legality(
        board,
        puzzle.best_move,
        puzzle.principal_variation,
    )
    if not best_legal or legal_pv != total_pv:
        raise ValueError(f"Puzzle {puzzle.puzzle_id} has illegal ground-truth PV.")

    # Schema enforces 1..4 unique motifs; prioritize most specific tactical motifs first.
    motifs = list(puzzle.tactical_motifs)[:4]
    explanation = generate_factual_explanation(
        board,
        puzzle.best_move,
        puzzle.principal_variation,
        motifs,
        seed_key=puzzle.puzzle_id,
    )

    analysis = TacticalAnalysis(
        best_move=puzzle.best_move,
        principal_variation=list(puzzle.principal_variation),
        tactical_motifs=motifs,
        eval_bucket=eval_bucket,
        explanation=explanation,
    )
    user_prompt = format_board_prompt(puzzle.puzzle_fen, representation=representation)
    assistant_json = analysis.model_dump_json()

    return {
        "puzzle_id": puzzle.puzzle_id,
        "elo_band": puzzle.elo_band,
        "zobrist_hash": puzzle.zobrist_hash,
        "eval_bucket": eval_bucket.value,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def _evaluate_chunk_worker(
    args: tuple[list[str], str, int, int, int, BoardRepresentation],
) -> list[dict[str, object]]:
    """Process a chunk of serialized PuzzleRecords with one dedicated Stockfish worker."""
    raw_puzzles, stockfish_path, depth, nodes, mate_score_cp, representation = args
    results: list[dict[str, object]] = []
    with StockfishOracle(
        stockfish_path=stockfish_path,
        depth=depth,
        nodes=nodes,
        threads=1,
        hash_mb=32,
        mate_score_cp=mate_score_cp,
    ) as oracle:
        assert oracle._engine is not None
        limit = chess.engine.Limit(depth=depth, nodes=nodes)
        for raw in raw_puzzles:
            puzzle = PuzzleRecord.model_validate_json(raw)
            board = parse_fen(puzzle.puzzle_fen)
            sim = board.copy(stack=False)
            sim.push(chess.Move.from_uci(puzzle.best_move))
            if sim.is_checkmate():
                cp_white = mate_score_cp if board.turn == chess.WHITE else -mate_score_cp
            elif sim.is_stalemate() or sim.is_insufficient_material():
                cp_white = 0
            else:
                info = oracle._engine.analyse(sim, limit)
                score = info["score"].pov(chess.WHITE).score(mate_score=mate_score_cp)
                cp_white = 0 if score is None else int(score)
                cp_white = max(-mate_score_cp, min(mate_score_cp, cp_white))

            bucket = cp_to_eval_bucket(cp_white)
            results.append(build_sft_example(puzzle, bucket, representation=representation))
    return results


def prepare_sft_split(
    input_path: Path,
    output_path: Path,
    *,
    representation: BoardRepresentation = "fen_plus_ascii",
    stockfish_path: str = "stockfish",
    depth: int = 8,
    nodes: int = 15_000,
    mate_score_cp: int = 1000,
    workers: int = 4,
    limit: int | None = None,
) -> dict[str, object]:
    """Generate a Stockfish-labeled, schema-validated SFT JSONL file from a puzzle split."""
    puzzles = load_puzzles_jsonl(input_path)
    if limit is not None:
        puzzles = puzzles[:limit]
    if not puzzles:
        raise ValueError(f"No puzzles found in {input_path}")

    resolved_sf = resolve_stockfish_path(stockfish_path) or stockfish_path
    serialized = [p.model_dump_json() for p in puzzles]

    worker_count = max(1, min(workers, os.cpu_count() or 1, len(serialized)))
    chunk_size = max(1, min(250, (len(serialized) + worker_count - 1) // worker_count))
    chunks = [
        (
            serialized[i : i + chunk_size],
            resolved_sf,
            depth,
            nodes,
            mate_score_cp,
            representation,
        )
        for i in range(0, len(serialized), chunk_size)
    ]

    records: list[dict[str, object]] = []
    if worker_count == 1:
        for chunk in chunks:
            records.extend(_evaluate_chunk_worker(chunk))
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            for idx, batch in enumerate(pool.map(_evaluate_chunk_worker, chunks), start=1):
                records.extend(batch)
                if idx % 10 == 0 or len(records) == len(serialized):
                    print(
                        f"[{output_path.name}] prepared {len(records)}/{len(serialized)} examples",
                        flush=True,
                    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    bucket_counts: Counter[str] = Counter()
    with output_path.open("wb") as fh:
        for rec in records:
            bucket_counts[str(rec["eval_bucket"])] += 1
            line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            hasher.update(line)

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "representation": representation,
        "count": len(records),
        "sha256": hasher.hexdigest(),
        "eval_bucket_distribution": dict(sorted(bucket_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage 1 SFT chat datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    parser.add_argument("--train-in", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-in", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prep_cfg = cfg["data_prep"]
    representation: BoardRepresentation = cfg["model"]["representation"]
    workers = args.workers if args.workers is not None else int(prep_cfg["workers"])

    val_info = prepare_sft_split(
        args.val_in,
        args.out_dir / "val_sft.jsonl",
        representation=representation,
        stockfish_path=str(prep_cfg["stockfish_path"]),
        depth=int(prep_cfg["stockfish_depth"]),
        nodes=int(prep_cfg["stockfish_nodes"]),
        mate_score_cp=int(prep_cfg["mate_score_cp"]),
        workers=workers,
        limit=args.limit_val,
    )
    train_info = prepare_sft_split(
        args.train_in,
        args.out_dir / "train_sft.jsonl",
        representation=representation,
        stockfish_path=str(prep_cfg["stockfish_path"]),
        depth=int(prep_cfg["stockfish_depth"]),
        nodes=int(prep_cfg["stockfish_nodes"]),
        mate_score_cp=int(prep_cfg["mate_score_cp"]),
        workers=workers,
        limit=args.limit_train,
    )

    manifest = {
        "config_path": str(args.config),
        "representation": representation,
        "splits": {"train_sft": train_info, "val_sft": val_info},
    }
    manifest_path = args.out_dir / "sft_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
