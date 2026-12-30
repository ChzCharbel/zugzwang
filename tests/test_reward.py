"""Unit tests for deterministic reward scoring and optional Stockfish integration."""

from __future__ import annotations

import json
import math

import chess
import pytest

from zugzwang.board import compute_zobrist_hash
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.reward import (
    StockfishOracle,
    compute_motif_f1,
    compute_tactics_reward,
    resolve_stockfish_path,
    score_response,
)

ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


class StubEvaluator:
    """Deterministic stub MoveEvaluator returning predefined centipawn loss values."""

    def __init__(self, cpl_by_move: dict[str, float]) -> None:
        self.cpl_by_move = cpl_by_move
        self.calls: int = 0

    def compute_cpl(
        self,
        board: chess.Board,
        optimal_move_uci: str,
        candidate_move_uci: str,
    ) -> float:
        self.calls += 1
        return self.cpl_by_move.get(candidate_move_uci, 200.0)


def _sample_puzzle() -> PuzzleRecord:
    return PuzzleRecord(
        puzzle_id="p_italian",
        puzzle_fen=ITALIAN_FEN,
        setup_move="g8f6",
        best_move="f3g5",
        principal_variation=["f3g5", "e8g8", "c4f7"],
        rating=1650,
        elo_band="1400-1800",
        tactical_motifs=["kingsideAttack", "fork"],
        zobrist_hash=compute_zobrist_hash(ITALIAN_FEN),
    )


def _make_json(
    best_move: str = "f3g5",
    pv: list[str] | None = None,
    motifs: list[str] | None = None,
    eval_bucket: str = "winning_white",
    explanation: str = "Ng5 attacks f7 immediately while opening lines toward the king.",
) -> str:
    return json.dumps(
        {
            "best_move": best_move,
            "principal_variation": pv if pv is not None else [best_move, "e8g8", "c4f7"],
            "tactical_motifs": motifs if motifs is not None else ["kingsideAttack", "fork"],
            "eval_bucket": eval_bucket,
            "explanation": explanation,
        }
    )


def test_motif_f1_cases() -> None:
    assert compute_motif_f1(["fork", "pin"], ["fork", "pin"]) == pytest.approx(1.0)
    assert compute_motif_f1(["fork"], ["fork", "pin"]) == pytest.approx(2 / 3)
    assert compute_motif_f1(["skewer"], ["fork", "pin"]) == pytest.approx(0.0)


def test_tactics_reward_decay_and_blunder_cutoff() -> None:
    assert compute_tactics_reward(0.0, is_exact_match=True) == 1.0
    assert compute_tactics_reward(50.0, is_exact_match=False) == pytest.approx(math.exp(-0.5))
    assert compute_tactics_reward(150.0, is_exact_match=False) == pytest.approx(math.exp(-1.5))
    assert compute_tactics_reward(150.1, is_exact_match=False) == 0.0


def test_score_response_perfect_exact_match_skips_stockfish() -> None:
    stub = StubEvaluator({})
    result = score_response(_make_json(), _sample_puzzle(), evaluator=stub)

    assert result.r_schema == 1.0
    assert result.r_legal == pytest.approx(1.0)
    assert result.r_tactics == 1.0
    assert result.r_motifs == pytest.approx(1.0)
    assert result.r_total == pytest.approx(1.0)
    assert result.exact_match is True
    assert result.cpl == 0.0
    assert stub.calls == 0


def test_score_response_anti_reward_hacking_on_broken_json() -> None:
    stub = StubEvaluator({})
    bad_output = "```json\n" + _make_json() + "\n```"
    result = score_response(bad_output, _sample_puzzle(), evaluator=stub)

    assert result.r_schema == 0.0
    assert result.r_legal == 0.0
    assert result.r_tactics == 0.0
    assert result.r_motifs == 0.0
    assert result.r_total == 0.0
    assert result.best_move_legal is False
    assert stub.calls == 0


def test_score_response_illegal_move_zeroes_legal_and_tactics() -> None:
    stub = StubEvaluator({})
    illegal_json = _make_json(best_move="f3h8", pv=["f3h8"])
    result = score_response(illegal_json, _sample_puzzle(), evaluator=stub)

    assert result.r_schema == 1.0
    assert result.r_legal == 0.0
    assert result.r_tactics == 0.0
    assert result.r_motifs == pytest.approx(1.0)
    assert result.r_total == pytest.approx(0.15 + 0.15)
    assert result.best_move_legal is False
    assert result.cpl is None
    assert stub.calls == 0


def test_score_response_suboptimal_legal_move_and_blunder() -> None:
    stub = StubEvaluator({"e1g1": 40.0, "c4b5": 220.0})

    # Legal suboptimal move with partial PV legality (1 of 3 legal)
    subopt = _make_json(best_move="e1g1", pv=["e1g1", "e8e5", "c4f7"], motifs=["fork"])
    res_sub = score_response(subopt, _sample_puzzle(), evaluator=stub)
    assert res_sub.best_move_legal is True
    assert res_sub.exact_match is False
    assert res_sub.cpl == 40.0
    assert res_sub.r_legal == pytest.approx(0.7 + 0.3 * (1 / 3))
    assert res_sub.r_tactics == pytest.approx(math.exp(-0.4))
    assert res_sub.r_motifs == pytest.approx(2 / 3)

    # Legal blunder (>150 cp) gets 0.0 tactical reward
    blunder = _make_json(best_move="c4b5", pv=["c4b5"])
    res_blunder = score_response(blunder, _sample_puzzle(), evaluator=stub)
    assert res_blunder.best_move_legal is True
    assert res_blunder.cpl == 220.0
    assert res_blunder.r_tactics == 0.0


@pytest.mark.skipif(
    resolve_stockfish_path() is None,
    reason="Stockfish binary not found (set STOCKFISH_PATH or place stockfish.exe in repo root)",
)
def test_stockfish_oracle_integration_mate_in_one() -> None:
    # White to move: Qxf7# (h5f7) is mate in 1; a2a3 loses the forced mate
    mate_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    board = chess.Board(mate_fen)
    with StockfishOracle(depth=10, nodes=20_000, threads=1) as oracle:
        assert oracle.compute_cpl(board, "h5f7", "h5f7") == 0.0
        blunder_cpl = oracle.compute_cpl(board, "h5f7", "a2a3")
        assert blunder_cpl > 150.0
