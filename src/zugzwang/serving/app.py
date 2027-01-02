"""Production FastAPI gateway with Redis Zobrist cache, legality guardrail, and Prometheus."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from zugzwang.board import compute_zobrist_hash, format_board_prompt, parse_fen
from zugzwang.eval.benchmark import SYSTEM_PROMPT
from zugzwang.schema import AnalyzeRequest, AnalyzeResponse
from zugzwang.serving.cache import AnalysisCache, InMemoryZobristCache, RedisZobristCache
from zugzwang.serving.config import ServingSettings, load_serving_settings
from zugzwang.serving.guardrail import build_guardrail_retry_prompt, validate_model_output
from zugzwang.serving.inference import AsyncInferenceClient, InferenceError, OpenAIAsyncClient
from zugzwang.serving.metrics import ServingMetrics


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter (NFR-05)."""

    def __init__(self, requests_per_minute: int, window_s: float = 60.0) -> None:
        self._limit = requests_per_minute
        self._window_s = window_s
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self._window_s
        bucket = self._buckets[client_key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._limit:
            retry_after = max(1, int(self._window_s - (now - bucket[0])))
            return False, retry_after
        bucket.append(now)
        return True, 0


def create_app(
    *,
    settings: ServingSettings | None = None,
    cache: AnalysisCache | None = None,
    inference_client: AsyncInferenceClient | None = None,
    metrics: ServingMetrics | None = None,
) -> FastAPI:
    """Build a configured Zugzwang FastAPI application with injectable dependencies."""
    cfg = settings or load_serving_settings()
    app_metrics = metrics or ServingMetrics()
    rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit_rpm)

    owns_cache = cache is None
    owns_client = inference_client is None

    resolved_cache: AnalysisCache
    if cache is not None:
        resolved_cache = cache
    elif cfg.redis_url:
        resolved_cache = RedisZobristCache(
            cfg.redis_url,
            ttl_seconds=cfg.cache_ttl_seconds,
            key_prefix=cfg.cache_key_prefix,
        )
    else:
        resolved_cache = InMemoryZobristCache(ttl_seconds=cfg.cache_ttl_seconds)

    resolved_client: AsyncInferenceClient = inference_client or OpenAIAsyncClient(
        base_url=cfg.inference_base_url,
        model=cfg.inference_model,
        api_key=cfg.inference_api_key,
        timeout_s=cfg.inference_timeout_s,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_client:
                await resolved_client.close()
            if owns_cache:
                await resolved_cache.close()

    app = FastAPI(
        title="Zugzwang Chess Tactical Analysis API",
        version="1.0.0",
        description=(
            "Low-latency FastAPI gateway serving GRPO-aligned Qwen2.5-3B chess tactical "
            "analysis with Redis 64-bit Zobrist caching, python-chess legality guardrails, "
            "and Prometheus observability."
        ),
        lifespan=lifespan,
    )

    dashboard_html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(
        encoding="utf-8"
    )

    @app.get("/", response_class=HTMLResponse, tags=["demo"])
    async def demo_dashboard() -> HTMLResponse:
        return HTMLResponse(content=dashboard_html)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        app_metrics.requests_total.labels(endpoint="/health", status_code="200").inc()
        return {"status": "ok", "model_version": cfg.inference_model}

    @app.get("/ready", tags=["ops"])
    async def ready(response: Response) -> dict[str, object]:
        redis_ok = await resolved_cache.ping()
        inference_ok = await resolved_client.is_healthy()
        if not inference_ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            app_metrics.requests_total.labels(endpoint="/ready", status_code="503").inc()
            return {
                "status": "not_ready",
                "redis": "ok" if redis_ok else "degraded",
                "inference": "unreachable",
                "model_version": cfg.inference_model,
            }

        app_metrics.requests_total.labels(endpoint="/ready", status_code="200").inc()
        return {
            "status": "ready" if redis_ok else "degraded_cache",
            "redis": "ok" if redis_ok else "degraded",
            "inference": "ok",
            "model_version": cfg.inference_model,
        }

    @app.get("/metrics", tags=["ops"])
    async def prometheus_metrics() -> Response:
        return Response(
            content=generate_latest(app_metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post("/v1/analyze", response_model=AnalyzeResponse, tags=["inference"])
    async def analyze(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        req_start = time.perf_counter()
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = rate_limiter.allow(client_ip)
        if not allowed:
            app_metrics.rate_limited_total.inc()
            app_metrics.requests_total.labels(endpoint="/v1/analyze", status_code="429").inc()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
                headers={"Retry-After": str(retry_after)},
            )

        board = parse_fen(payload.fen)
        zobrist_hash = compute_zobrist_hash(board)

        if payload.bypass_cache:
            app_metrics.cache_total.labels(result="bypass").inc()
        else:
            cached = await resolved_cache.get(zobrist_hash)
            if cached is not None:
                elapsed_s = time.perf_counter() - req_start
                app_metrics.cache_total.labels(result="hit").inc()
                app_metrics.request_latency_seconds.labels(cache_hit="true").observe(elapsed_s)
                app_metrics.requests_total.labels(endpoint="/v1/analyze", status_code="200").inc()
                return AnalyzeResponse(
                    analysis=cached,
                    cache_hit=True,
                    guardrail_triggered=False,
                    latency_ms=round(elapsed_s * 1000.0, 2),
                    model_version=cfg.inference_model,
                    zobrist_hash=zobrist_hash,
                )
            app_metrics.cache_total.labels(result="miss").inc()

        board_prompt = format_board_prompt(payload.fen, representation=cfg.representation)
        try:
            raw_output, inf_ms = await resolved_client.generate(
                SYSTEM_PROMPT,
                board_prompt,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
            )
        except InferenceError as exc:
            app_metrics.requests_total.labels(endpoint="/v1/analyze", status_code="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        app_metrics.inference_latency_seconds.labels(attempt="initial").observe(inf_ms / 1000.0)
        check = validate_model_output(raw_output, board)
        guardrail_triggered = False

        if check.illegal_move_detected:
            app_metrics.illegal_move_detected_total.inc()

        if check.is_valid:
            app_metrics.guardrail_total.labels(outcome="passed_first_try").inc()
        else:
            guardrail_triggered = True
            for _attempt in range(cfg.max_retries):
                retry_prompt = build_guardrail_retry_prompt(
                    board_prompt,
                    board,
                    check.failure_reason or "Invalid model output.",
                )
                try:
                    retry_raw, retry_ms = await resolved_client.generate(
                        SYSTEM_PROMPT,
                        retry_prompt,
                        temperature=cfg.retry_temperature,
                        max_tokens=cfg.max_tokens,
                    )
                except InferenceError as exc:
                    app_metrics.guardrail_total.labels(outcome="retry_failed").inc()
                    app_metrics.requests_total.labels(
                        endpoint="/v1/analyze", status_code="503"
                    ).inc()
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from exc

                app_metrics.inference_latency_seconds.labels(attempt="retry").observe(
                    retry_ms / 1000.0
                )
                check = validate_model_output(retry_raw, board)
                if check.illegal_move_detected:
                    app_metrics.illegal_move_detected_total.inc()
                if check.is_valid:
                    app_metrics.guardrail_total.labels(outcome="retry_succeeded").inc()
                    break

        if not check.is_valid or check.analysis is None:
            app_metrics.guardrail_total.labels(outcome="retry_failed").inc()
            app_metrics.requests_total.labels(endpoint="/v1/analyze", status_code="502").inc()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"Model output failed deterministic legality guardrail after "
                    f"{cfg.max_retries} retry(s): {check.failure_reason}"
                ),
            )

        await resolved_cache.set(zobrist_hash, check.analysis)
        elapsed_s = time.perf_counter() - req_start
        app_metrics.request_latency_seconds.labels(cache_hit="false").observe(elapsed_s)
        app_metrics.requests_total.labels(endpoint="/v1/analyze", status_code="200").inc()

        return AnalyzeResponse(
            analysis=check.analysis,
            cache_hit=False,
            guardrail_triggered=guardrail_triggered,
            latency_ms=round(elapsed_s * 1000.0, 2),
            model_version=cfg.inference_model,
            zobrist_hash=zobrist_hash,
        )

    return app


app = create_app()
