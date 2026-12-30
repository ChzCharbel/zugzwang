"""Unit tests for benchmark aggregation, runner provenance, and CI Eval Gate."""

from __future__ import annotations

import json

import chess

from zugzwang.board import compute_zobrist_hash
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.benchmark import (
    EvalGateConfig,
    aggregate_metrics,
    check_eval_gate,
    run_benchmark,
)
from zugzwang.eval.reward import RewardBreakdown

ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


class StubClient:
    def __init__(self, responses: list[str], latency_ms: float = 120.0) -> None:
        self._responses = iter(responses)
        self._latency_ms = latency_ms

    def predict(self, system_prompt: str, user_prompt: str) -> tuple[str, float]:
        assert "Zugzwang" in system_prompt
        assert "FEN:" in user_prompt
        return next(self._responses), self._latency_ms


class ZeroCplEvaluator:
    def compute_cpl(
        self,
        board: chess.Board,
        optimal_move_uci: str,
        candidate_move_uci: str,
    ) -> float:
        return 25.0


def _breakdown(
    puzzle_id: str,
    *,
    elo_band: str = "1400-1800",
    valid: bool = True,
    legal: bool = True,
    exact: bool = True,
    cpl: float | None = 0.0,
    motifs: float = 1.0,
    total: float = 1.0,
) -> RewardBreakdown:
    return RewardBreakdown(
        puzzle_id=puzzle_id,
        elo_band=elo_band,
        r_schema=1.0 if valid else 0.0,
        r_legal=1.0 if legal else 0.0,
        r_tactics=1.0 if exact else 0.5,
        r_motifs=motifs,
        r_total=total,
        best_move_legal=legal,
        exact_match=exact,
        cpl=cpl,
    )


def test_aggregate_metrics_computes_overall_and_elo_slices() -> None:
    breakdowns = [
        _breakdown("p1", elo_band="1000-1400", cpl=0.0, exact=True, total=1.0),
        _breakdown("p2", elo_band="1400-1800", cpl=40.0, exact=False, total=0.7),
    ]
    summary = aggregate_metrics(breakdowns, [100.0, 200.0])

    assert summary.total_puzzles == 2
    assert summary.json_valid_rate == 1.0
    assert summary.legal_move_rate == 1.0
    assert summary.exact_match_rate == 0.5
    assert summary.avg_cpl == 20.0
    assert summary.p50_latency_ms == 150.0
    assert summary.p95_latency_ms == 195.0
    assert set(summary.by_elo_band.keys()) == {"1000-1400", "1400-1800"}


def test_eval_gate_passes_and_catches_regressions() -> None:
    gate = EvalGateConfig(
        min_json_valid_rate=0.97,
        min_legal_move_rate=0.90,
        max_legality_regression=0.01,
        max_cpl_regression=15.0,
    )
    champion = aggregate_metrics(
        [_breakdown(f"c{i}", cpl=20.0) for i in range(100)],
        [100.0] * 100,
    )

    # Candidate improving CPL passes
    strong_candidate = aggregate_metrics(
        [_breakdown(f"n{i}", cpl=12.0) for i in range(100)],
        [90.0] * 100,
    )
    passed, failures = check_eval_gate(strong_candidate, champion, gate)
    assert passed is True
    assert failures == []

    # Candidate regressing CPL by +25 cp fails
    regressed_cpl = aggregate_metrics(
        [_breakdown(f"r{i}", cpl=45.0) for i in range(100)],
        [90.0] * 100,
    )
    passed, failures = check_eval_gate(regressed_cpl, champion, gate)
    assert passed is False
    assert any("Avg CPL regressed" in msg for msg in failures)

    # Candidate below minimum JSON validity and legality fails
    weak_candidate = aggregate_metrics(
        [_breakdown("w1", valid=False, legal=False, exact=False, cpl=None, total=0.0)],
        [90.0],
    )
    passed, failures = check_eval_gate(weak_candidate, None, gate)
    assert passed is False
    assert len(failures) == 2


def test_run_benchmark_produces_provenance_report() -> None:
    puzzle = PuzzleRecord(
        puzzle_id="p_bench",
        puzzle_fen=ITALIAN_FEN,
        setup_move="g8f6",
        best_move="f3g5",
        principal_variation=["f3g5", "e8g8", "c4f7"],
        rating=1650,
        elo_band="1400-1800",
        tactical_motifs=["kingsideAttack", "fork"],
        zobrist_hash=compute_zobrist_hash(ITALIAN_FEN),
    )
    good_json = json.dumps(
        {
            "best_move": "f3g5",
            "principal_variation": ["f3g5", "e8g8", "c4f7"],
            "tactical_motifs": ["kingsideAttack", "fork"],
            "eval_bucket": "winning_white",
            "explanation": "Ng5 attacks f7 immediately while opening lines toward the king.",
        }
    )

    report = run_benchmark(
        puzzles=[puzzle],
        client=StubClient([good_json], latency_ms=85.0),
        evaluator=ZeroCplEvaluator(),
        run_id="EXP-TEST",
        model_id="stub-model",
        representation="fen_plus_ascii",
        dataset_path="data/processed/test.jsonl",
        dataset_sha256="a" * 64,
        stockfish_version="stub-sf",
        seed=42,
    )

    assert report.run_id == "EXP-TEST"
    assert report.summary.exact_match_rate == 1.0
    assert report.summary.avg_cpl == 0.0
    assert report.summary.p50_latency_ms == 85.0
