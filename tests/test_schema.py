"""Unit tests for strict Pydantic I/O contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from zugzwang.board import compute_zobrist_hash
from zugzwang.schema import AnalyzeRequest, AnalyzeResponse, EvalBucket, TacticalAnalysis

ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def _valid_analysis_payload() -> dict:
    return {
        "best_move": "f3g5",
        "principal_variation": ["f3g5", "e8g8", "d1h5"],
        "tactical_motifs": ["kingsideAttack", "fork"],
        "eval_bucket": "winning_white",
        "explanation": (
            "Ng5 targets f7 and opens the diagonal for Qh5 with decisive kingside pressure."
        ),
    }


def test_tactical_analysis_valid_payload() -> None:
    analysis = TacticalAnalysis.model_validate(_valid_analysis_payload())
    assert analysis.best_move == "f3g5"
    assert analysis.eval_bucket == EvalBucket.WINNING_WHITE
    assert len(analysis.principal_variation) == 3


def test_tactical_analysis_rejects_extra_fields() -> None:
    payload = _valid_analysis_payload()
    payload["unexpected_field"] = "hallucinated"
    with pytest.raises(ValidationError):
        TacticalAnalysis.model_validate(payload)


def test_tactical_analysis_requires_pv_to_start_with_best_move() -> None:
    payload = _valid_analysis_payload()
    payload["principal_variation"] = ["e1g1", "e8g8"]
    with pytest.raises(ValidationError, match="principal_variation\\[0\\]"):
        TacticalAnalysis.model_validate(payload)


def test_tactical_analysis_rejects_unknown_or_duplicate_motifs() -> None:
    unknown = _valid_analysis_payload()
    unknown["tactical_motifs"] = ["madeUpMotif"]
    with pytest.raises(ValidationError):
        TacticalAnalysis.model_validate(unknown)

    duplicate = _valid_analysis_payload()
    duplicate["tactical_motifs"] = ["fork", "fork"]
    with pytest.raises(ValidationError):
        TacticalAnalysis.model_validate(duplicate)


def test_tactical_analysis_rejects_markdown_fences_in_explanation() -> None:
    payload = _valid_analysis_payload()
    payload["explanation"] = "```json\nNg5 attacks f7 decisively.\n```"
    with pytest.raises(ValidationError, match="markdown code fences"):
        TacticalAnalysis.model_validate(payload)


def test_tactical_analysis_accepts_promotion_uci_move() -> None:
    payload = _valid_analysis_payload()
    payload["best_move"] = "e7e8q"
    payload["principal_variation"] = ["e7e8q"]
    analysis = TacticalAnalysis.model_validate(payload)
    assert analysis.best_move == "e7e8q"


def test_analyze_request_and_response_contracts() -> None:
    req = AnalyzeRequest(fen=f" {ITALIAN_FEN} ")
    assert req.fen == ITALIAN_FEN
    assert req.bypass_cache is False

    resp = AnalyzeResponse(
        analysis=TacticalAnalysis.model_validate(_valid_analysis_payload()),
        cache_hit=True,
        guardrail_triggered=False,
        latency_ms=4.2,
        model_version="qwen2.5-3b-exp04-q4km",
        zobrist_hash=compute_zobrist_hash(ITALIAN_FEN),
    )
    assert resp.cache_hit is True
    assert len(resp.zobrist_hash) == 16
