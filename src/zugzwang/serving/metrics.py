"""Prometheus observability metrics for the Zugzwang FastAPI gateway (FR-06)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram


class ServingMetrics:
    """Encapsulated Prometheus metrics bound to a dedicated CollectorRegistry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.requests_total = Counter(
            "zugzwang_requests_total",
            "Total HTTP requests handled by the Zugzwang serving gateway.",
            labelnames=("endpoint", "status_code"),
            registry=self.registry,
        )
        self.cache_total = Counter(
            "zugzwang_cache_total",
            "Zobrist cache outcomes (hit, miss, bypass).",
            labelnames=("result",),
            registry=self.registry,
        )
        self.guardrail_total = Counter(
            "zugzwang_guardrail_total",
            "Deterministic python-chess guardrail outcomes.",
            labelnames=("outcome",),
            registry=self.registry,
        )
        self.illegal_move_detected_total = Counter(
            "zugzwang_illegal_move_detected_total",
            "Total illegal UCI moves intercepted by the python-chess guardrail.",
            registry=self.registry,
        )
        self.rate_limited_total = Counter(
            "zugzwang_rate_limited_total",
            "Total requests rejected by per-client rate limiting.",
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "zugzwang_request_latency_seconds",
            "End-to-end latency of POST /v1/analyze in seconds.",
            labelnames=("cache_hit",),
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
            registry=self.registry,
        )
        self.inference_latency_seconds = Histogram(
            "zugzwang_inference_latency_seconds",
            "Upstream LLM inference latency in seconds.",
            labelnames=("attempt",),
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0),
            registry=self.registry,
        )
