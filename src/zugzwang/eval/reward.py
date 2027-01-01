"""Deterministic Stockfish oracle and multi-objective reward function (ML-SRS §4)."""

from __future__ import annotations

import json
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import chess
import chess.engine
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from zugzwang.board import check_pv_legality, parse_fen
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.schema import TACTICAL_MOTIFS, TacticalAnalysis


class MoveEvaluator(Protocol):
    """Protocol for evaluating centipawn loss of a candidate legal move."""

    def compute_cpl(
        self,
        board: chess.Board,
        optimal_move_uci: str,
        candidate_move_uci: str,
    ) -> float: ...


class RewardWeights(BaseModel):
    """Multi-objective weights summing to 1.0 (ML-SRS §4.2)."""

    model_config = ConfigDict(extra="forbid")

    schema_weight: float = Field(default=0.15, alias="schema", ge=0.0, le=1.0)
    legal: float = Field(default=0.25, ge=0.0, le=1.0)
    tactics: float = Field(default=0.45, ge=0.0, le=1.0)
    motifs: float = Field(default=0.15, ge=0.0, le=1.0)


class RewardBreakdown(BaseModel):
    """Detailed deterministic reward decomposition for a single puzzle prediction."""

    model_config = ConfigDict(extra="forbid")

    puzzle_id: str
    elo_band: str
    r_schema: float = Field(..., ge=0.0, le=1.0)
    r_legal: float = Field(..., ge=0.0, le=1.0)
    r_tactics: float = Field(..., ge=0.0, le=1.0)
    r_motifs: float = Field(..., ge=0.0, le=1.0)
    r_total: float = Field(..., ge=0.0, le=1.0)
    best_move_legal: bool
    exact_match: bool
    cpl: float | None = Field(default=None, ge=0.0)


def resolve_stockfish_path(configured_path: str = "stockfish") -> str | None:
    """Locate the Stockfish binary via STOCKFISH_PATH, configured path, PATH, or local repo."""
    candidates: list[str] = []
    env_path = os.getenv("STOCKFISH_PATH")
    if env_path:
        candidates.append(env_path)
    if configured_path:
        candidates.append(configured_path)
    candidates.extend(
        [
            "stockfish.exe",
            "stockfish",
            "/usr/games/stockfish",
            "/usr/bin/stockfish",
            str(Path("bin") / "stockfish.exe"),
            str(Path("bin") / "stockfish"),
        ]
    )

    for candidate in candidates:
        path_obj = Path(candidate)
        if path_obj.is_file():
            return str(path_obj.resolve())
        found = shutil.which(candidate)
        if found:
            return found

    return None


class StockfishOracle:
    """Deterministic Stockfish UCI evaluator with fixed depth/nodes and single thread."""

    def __init__(
        self,
        stockfish_path: str = "stockfish",
        *,
        depth: int | None = 12,
        nodes: int | None = 50_000,
        threads: int = 1,
        hash_mb: int = 64,
        mate_score_cp: int = 1000,
    ) -> None:
        self.stockfish_path = resolve_stockfish_path(stockfish_path) or stockfish_path
        self.depth = depth
        self.nodes = nodes
        self.threads = threads
        self.hash_mb = hash_mb
        self.mate_score_cp = mate_score_cp
        self._engine: chess.engine.SimpleEngine | None = None

    def __enter__(self) -> StockfishOracle:
        self._engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
        self._engine.configure({"Threads": self.threads, "Hash": self.hash_mb})
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    @property
    def engine_name(self) -> str:
        if self._engine is None:
            return "uninitialized"
        return str(self._engine.id.get("name", "stockfish"))

    def _limit(self) -> chess.engine.Limit:
        return chess.engine.Limit(depth=self.depth, nodes=self.nodes)

    def evaluate_move_cp(self, board: chess.Board, move_uci: str) -> int:
        """Evaluate a legal move in centipawns from the moving player's perspective."""
        if self._engine is None:
            raise RuntimeError("StockfishOracle must be opened with a 'with' context manager.")

        mover_color = board.turn
        sim_board = board.copy(stack=False)
        move = chess.Move.from_uci(move_uci)
        if move not in sim_board.legal_moves:
            raise ValueError(f"Move {move_uci!r} is illegal for position {board.fen()!r}.")
        sim_board.push(move)

        if sim_board.is_checkmate():
            return self.mate_score_cp
        if sim_board.is_stalemate() or sim_board.is_insufficient_material():
            return 0

        info = self._engine.analyse(sim_board, self._limit())
        score = info["score"].pov(mover_color)
        cp = score.score(mate_score=self.mate_score_cp)
        if cp is None:
            return 0
        return max(-self.mate_score_cp, min(self.mate_score_cp, int(cp)))

    def compute_cpl(
        self,
        board: chess.Board,
        optimal_move_uci: str,
        candidate_move_uci: str,
    ) -> float:
        """Compute non-negative Centipawn Loss vs. the optimal puzzle move."""
        if candidate_move_uci == optimal_move_uci:
            return 0.0
        opt_cp = self.evaluate_move_cp(board, optimal_move_uci)
        cand_cp = self.evaluate_move_cp(board, candidate_move_uci)
        return float(max(0, opt_cp - cand_cp))


def parse_analysis_json(raw_output: str) -> TacticalAnalysis | None:
    """Strictly parse raw LLM text as a TacticalAnalysis JSON object with no wrapper."""
    cleaned = raw_output.strip()
    if not cleaned.startswith("{") or not cleaned.endswith("}"):
        return None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return TacticalAnalysis.model_validate(data)
    except ValidationError:
        return None


def compute_motif_f1(predicted: Sequence[str], ground_truth: Sequence[str]) -> float:
    """Compute set-level F1 score over the controlled tactical motif vocabulary."""
    pred_set = {m for m in predicted if m in TACTICAL_MOTIFS}
    true_set = {m for m in ground_truth if m in TACTICAL_MOTIFS}
    if not pred_set and not true_set:
        return 1.0
    if not pred_set or not true_set:
        return 0.0
    intersection = len(pred_set & true_set)
    if intersection == 0:
        return 0.0
    precision = intersection / len(pred_set)
    recall = intersection / len(true_set)
    return 2.0 * precision * recall / (precision + recall)


def compute_tactics_reward(
    cpl: float,
    *,
    is_exact_match: bool,
    blunder_cpl_cutoff: float = 150.0,
    cpl_decay_scale: float = 100.0,
) -> float:
    """Map Centipawn Loss to [0, 1] using exponential decay and hard blunder cutoff."""
    if is_exact_match:
        return 1.0
    if cpl < 0:
        cpl = 0.0
    if cpl > blunder_cpl_cutoff:
        return 0.0
    return math.exp(-cpl / cpl_decay_scale)


def score_response(
    raw_output: str,
    puzzle: PuzzleRecord,
    *,
    evaluator: MoveEvaluator | None = None,
    weights: RewardWeights | None = None,
    blunder_cpl_cutoff: float = 150.0,
    cpl_decay_scale: float = 100.0,
) -> RewardBreakdown:
    """Compute the multi-objective verifiable reward R_total (ML-SRS §4.2).

    Anti-reward-hacking gates:
      - If JSON schema parsing fails -> all rewards default to 0.0.
      - If best_move is illegal -> r_legal = 0.0 and r_tactics = 0.0.
    """
    w = weights or RewardWeights()
    analysis = parse_analysis_json(raw_output)
    if analysis is None:
        return RewardBreakdown(
            puzzle_id=puzzle.puzzle_id,
            elo_band=puzzle.elo_band,
            r_schema=0.0,
            r_legal=0.0,
            r_tactics=0.0,
            r_motifs=0.0,
            r_total=0.0,
            best_move_legal=False,
            exact_match=False,
            cpl=None,
        )

    r_schema = 1.0
    r_motifs = compute_motif_f1(analysis.tactical_motifs, puzzle.tactical_motifs)

    board = parse_fen(puzzle.puzzle_fen)
    best_legal, legal_pv, total_pv = check_pv_legality(
        board,
        analysis.best_move,
        analysis.principal_variation,
    )

    if not best_legal:
        r_legal = 0.0
        r_tactics = 0.0
        exact_match = False
        cpl: float | None = None
    else:
        pv_ratio = legal_pv / max(1, total_pv)
        r_legal = 0.7 + 0.3 * pv_ratio
        exact_match = analysis.best_move == puzzle.best_move
        if exact_match:
            cpl = 0.0
            r_tactics = 1.0
        elif evaluator is not None:
            cpl = evaluator.compute_cpl(board, puzzle.best_move, analysis.best_move)
            r_tactics = compute_tactics_reward(
                cpl,
                is_exact_match=False,
                blunder_cpl_cutoff=blunder_cpl_cutoff,
                cpl_decay_scale=cpl_decay_scale,
            )
        else:
            cpl = None
            r_tactics = 0.0

    r_total = (
        w.schema_weight * r_schema + w.legal * r_legal + w.tactics * r_tactics + w.motifs * r_motifs
    )

    return RewardBreakdown(
        puzzle_id=puzzle.puzzle_id,
        elo_band=puzzle.elo_band,
        r_schema=r_schema,
        r_legal=r_legal,
        r_tactics=r_tactics,
        r_motifs=r_motifs,
        r_total=r_total,
        best_move_legal=best_legal,
        exact_match=exact_match,
        cpl=cpl,
    )
