"""Unit tests for benchmark aggregation, runner provenance, and CI Eval Gate."""

from __future__ import annotations

import io
import json
from email.message import Message
from pathlib import Path
from urllib import error as urllib_error

import chess
import pytest

from zugzwang.board import compute_zobrist_hash
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.benchmark import (
    EvalGateConfig,
    OpenAICompatibleClient,
    aggregate_metrics,
    check_eval_gate,
    load_dotenv_file,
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


def test_run_benchmark_resumes_from_prediction_cache(tmp_path: Path) -> None:
    p1 = PuzzleRecord(
        puzzle_id="p_cache_1",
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
    cache_path = tmp_path / "preds.jsonl"

    calls = {"count": 0}

    class CountingClient:
        def predict(self, system_prompt: str, user_prompt: str) -> tuple[str, float]:
            calls["count"] += 1
            return good_json, 42.0

    # First run calls client once and populates cache
    run_benchmark(
        puzzles=[p1],
        client=CountingClient(),
        evaluator=ZeroCplEvaluator(),
        run_id="EXP-CACHE-1",
        model_id="stub",
        representation="fen_plus_ascii",
        dataset_path="test.jsonl",
        dataset_sha256="b" * 64,
        predictions_cache_path=cache_path,
        progress_every=0,
    )
    assert calls["count"] == 1
    assert cache_path.exists()

    # Second run reuses cache with zero API calls
    report = run_benchmark(
        puzzles=[p1],
        client=CountingClient(),
        evaluator=ZeroCplEvaluator(),
        run_id="EXP-CACHE-2",
        model_id="stub",
        representation="fen_plus_ascii",
        dataset_path="test.jsonl",
        dataset_sha256="b" * 64,
        predictions_cache_path=cache_path,
        progress_every=0,
    )
    assert calls["count"] == 1
    assert report.summary.exact_match_rate == 1.0


def test_openai_client_rpm_throttling_and_429_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = {"t": 0.0}
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now["t"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now["t"] += seconds

    attempts = {"count": 0}

    class FakeResp(io.BytesIO):
        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def fake_urlopen(req: object, timeout: float = 60.0) -> FakeResp:
        attempts["count"] += 1
        if attempts["count"] == 1:
            hdrs = Message()
            hdrs["Retry-After"] = "7"
            raise urllib_error.HTTPError("http://test", 429, "Too Many Requests", hdrs, None)
        body = json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]}).encode("utf-8")
        return FakeResp(body)

    monkeypatch.setattr("zugzwang.eval.benchmark.urllib_request.urlopen", fake_urlopen)

    client = OpenAICompatibleClient(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
        api_key="test-key",
        rpm=12.0,  # 5s minimum spacing
        max_retries=2,
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    content, _ = client.predict("sys", "usr")
    assert content == '{"ok": true}'
    assert attempts["count"] == 2
    assert sleeps[0] == 7.0  # Honored Retry-After header

    # Next immediate call must throttle by 5.0s for 12 RPM
    client.predict("sys", "usr")
    assert sleeps[-1] == pytest.approx(5.0)


def test_load_dotenv_file_sets_defaults_without_overriding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nGEMINI_API_KEY="secret-val"\nEXISTING_KEY=from_file\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "already_set")

    load_dotenv_file(env_file)
    import os

    assert os.environ["GEMINI_API_KEY"] == "secret-val"
    assert os.environ["EXISTING_KEY"] == "already_set"
