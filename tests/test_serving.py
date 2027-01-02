"""Unit and integration tests for the FastAPI serving stack, Zobrist cache, and guardrail."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from zugzwang.board import compute_zobrist_hash
from zugzwang.serving.app import create_app
from zugzwang.serving.cache import InMemoryZobristCache
from zugzwang.serving.config import ServingSettings, load_serving_settings
from zugzwang.serving.inference import InferenceError
from zugzwang.serving.metrics import ServingMetrics

ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
# Same board state, different halfmove/fullmove counters -> identical 64-bit Zobrist hash!
ITALIAN_FEN_DIFF_CLOCK = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 12"
CHECKMATE_FEN = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


def _make_json(best_move: str = "f3g5", pv: list[str] | None = None) -> str:
    return json.dumps(
        {
            "best_move": best_move,
            "principal_variation": pv if pv is not None else [best_move, "e8g8", "c4f7"],
            "tactical_motifs": ["kingsideAttack", "fork"],
            "eval_bucket": "winning_white",
            "explanation": "Ng5 attacks f7 immediately while opening lines toward the king.",
        }
    )


class ScriptedInferenceClient:
    """Deterministic async mock inference client recording prompts and call count."""

    def __init__(self, responses: list[str | Exception], *, healthy: bool = True) -> None:
        self._responses = list(responses)
        self._healthy = healthy
        self.calls: list[tuple[str, float]] = []

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> tuple[str, float]:
        self.calls.append((user_prompt, temperature))
        item = self._responses.pop(0) if self._responses else _make_json()
        if isinstance(item, Exception):
            raise item
        return item, 12.5

    async def is_healthy(self) -> bool:
        return self._healthy

    async def close(self) -> None:
        return None


class UnhealthyCache(InMemoryZobristCache):
    async def ping(self) -> bool:
        return False


def _build_client(
    responses: list[str | Exception],
    *,
    healthy_inference: bool = True,
    cache: InMemoryZobristCache | None = None,
    rate_limit_rpm: int = 120,
    max_retries: int = 1,
) -> tuple[TestClient, ScriptedInferenceClient]:
    mock_inf = ScriptedInferenceClient(responses, healthy=healthy_inference)
    settings = ServingSettings(
        inference_model="zugzwang-exp05-grpo-q4_k_m",
        redis_url=None,
        rate_limit_rpm=rate_limit_rpm,
        max_retries=max_retries,
    )
    app = create_app(
        settings=settings,
        cache=cache or InMemoryZobristCache(),
        inference_client=mock_inf,
        metrics=ServingMetrics(),
    )
    return TestClient(app), mock_inf


def test_demo_dashboard_root_returns_html() -> None:
    client, _ = _build_client([_make_json()])
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "zugzwang" in resp.text.lower()
    assert "/v1/analyze" in resp.text


def test_health_and_ready_endpoints() -> None:
    client, _ = _build_client([_make_json()], healthy_inference=True)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["model_version"] == "zugzwang-exp05-grpo-q4_k_m"

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    degraded_client, _ = _build_client([], cache=UnhealthyCache())
    r_deg = degraded_client.get("/ready")
    assert r_deg.status_code == 200
    assert r_deg.json()["status"] == "degraded_cache"

    down_client, _ = _build_client([], healthy_inference=False)
    r_down = down_client.get("/ready")
    assert r_down.status_code == 503
    assert r_down.json()["status"] == "not_ready"


def test_analyze_rejects_malformed_and_terminal_fens() -> None:
    client, mock_inf = _build_client([])
    assert client.post("/v1/analyze", json={"fen": "not-a-valid-fen"}).status_code == 422
    assert client.post("/v1/analyze", json={"fen": CHECKMATE_FEN}).status_code == 422
    assert len(mock_inf.calls) == 0


def test_analyze_zobrist_cache_hit_across_move_counters_and_bypass() -> None:
    client, mock_inf = _build_client([_make_json("f3g5"), _make_json("d2d3", ["d2d3"])])

    r1 = client.post("/v1/analyze", json={"fen": ITALIAN_FEN})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["cache_hit"] is False
    assert body1["guardrail_triggered"] is False
    assert body1["analysis"]["best_move"] == "f3g5"
    assert body1["zobrist_hash"] == compute_zobrist_hash(ITALIAN_FEN)
    assert len(mock_inf.calls) == 1

    # Different halfmove/fullmove clocks share the identical 64-bit Zobrist hash -> cache hit
    r2 = client.post("/v1/analyze", json={"fen": ITALIAN_FEN_DIFF_CLOCK})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["cache_hit"] is True
    assert body2["analysis"]["best_move"] == "f3g5"
    assert len(mock_inf.calls) == 1

    # bypass_cache=True forces fresh inference
    r3 = client.post("/v1/analyze", json={"fen": ITALIAN_FEN, "bypass_cache": True})
    assert r3.status_code == 200
    assert r3.json()["cache_hit"] is False
    assert r3.json()["analysis"]["best_move"] == "d2d3"
    assert len(mock_inf.calls) == 2


def test_guardrail_recovers_illegal_move_with_targeted_retry() -> None:
    illegal_json = _make_json(best_move="f3h8", pv=["f3h8"])
    legal_json = _make_json(best_move="f3g5", pv=["f3g5", "e8g8", "c4f7"])
    client, mock_inf = _build_client([illegal_json, legal_json], max_retries=1)

    resp = client.post("/v1/analyze", json={"fen": ITALIAN_FEN})
    assert resp.status_code == 200
    body = resp.json()
    assert body["guardrail_triggered"] is True
    assert body["analysis"]["best_move"] == "f3g5"
    assert len(mock_inf.calls) == 2
    retry_prompt, retry_temp = mock_inf.calls[1]
    assert "f3g5" in retry_prompt
    assert "IMPORTANT CORRECTION" in retry_prompt
    assert retry_temp == pytest.approx(0.2)


def test_guardrail_trims_illegal_pv_suffix_after_checkmate() -> None:
    mate_in_one_fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
    hallucinated_pv = json.dumps(
        {
            "best_move": "d1d8",
            "principal_variation": ["d1d8", "g8h7", "d8h8"],
            "tactical_motifs": ["crushing", "endgame"],
            "eval_bucket": "winning_white",
            "explanation": "White plays Rd8+ (d1d8). After Kh7, Rf6 keeps decisive control.",
        }
    )
    client, _ = _build_client([hallucinated_pv])

    resp = client.post("/v1/analyze", json={"fen": mate_in_one_fen})
    assert resp.status_code == 200
    body = resp.json()
    assert body["guardrail_triggered"] is False
    assert body["analysis"]["best_move"] == "d1d8"
    assert body["analysis"]["principal_variation"] == ["d1d8"]
    assert "Kh7" not in body["analysis"]["explanation"]
    assert "Rd8#" in body["analysis"]["explanation"]


def test_guardrail_returns_502_when_retries_exhausted_enforcing_nfr03() -> None:
    illegal_json = _make_json(best_move="f3h8", pv=["f3h8"])
    broken_json = "not valid json"
    client, mock_inf = _build_client([illegal_json, broken_json], max_retries=1)

    resp = client.post("/v1/analyze", json={"fen": ITALIAN_FEN})
    assert resp.status_code == 502
    assert "guardrail" in resp.json()["detail"].lower()
    assert len(mock_inf.calls) == 2

    metrics_text = client.get("/metrics").text
    assert 'zugzwang_guardrail_total{outcome="retry_failed"} 1.0' in metrics_text
    assert "zugzwang_illegal_move_detected_total 1.0" in metrics_text


def test_upstream_inference_error_returns_503() -> None:
    client, _ = _build_client([InferenceError("connection refused")])
    resp = client.post("/v1/analyze", json={"fen": ITALIAN_FEN})
    assert resp.status_code == 503


def test_rate_limiter_enforces_429_and_exposes_metrics() -> None:
    client, _ = _build_client([_make_json()], rate_limit_rpm=2)
    assert client.post("/v1/analyze", json={"fen": ITALIAN_FEN}).status_code == 200
    assert client.post("/v1/analyze", json={"fen": ITALIAN_FEN}).status_code == 200

    limited = client.post("/v1/analyze", json={"fen": ITALIAN_FEN})
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers

    metrics_text = client.get("/metrics").text
    assert "zugzwang_rate_limited_total 1.0" in metrics_text
    assert 'zugzwang_cache_total{result="hit"} 1.0' in metrics_text
    assert 'zugzwang_cache_total{result="miss"} 1.0' in metrics_text
    assert "zugzwang_request_latency_seconds_bucket" in metrics_text


def test_load_serving_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZUGZWANG_MODEL_ID", "custom-grpo-v2")
    monkeypatch.setenv("ZUGZWANG_REDIS_URL", "disabled")
    monkeypatch.setenv("ZUGZWANG_RATE_LIMIT_RPM", "60")

    cfg = load_serving_settings(Path("configs/serving.yaml"))
    assert cfg.inference_model == "custom-grpo-v2"
    assert cfg.redis_url is None
    assert cfg.rate_limit_rpm == 60
