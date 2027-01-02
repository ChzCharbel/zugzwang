"""Environment-overridable configuration for the Zugzwang serving gateway."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from zugzwang.board import BoardRepresentation


class ServingSettings(BaseModel):
    """Typed runtime settings loaded from configs/serving.yaml and ZUGZWANG_* env vars."""

    model_config = ConfigDict(extra="forbid")

    inference_base_url: str = Field(default="http://127.0.0.1:8080/v1")
    inference_model: str = Field(default="zugzwang-exp05-grpo-q4_k_m")
    inference_api_key: str | None = Field(default=None)
    representation: BoardRepresentation = Field(default="fen_plus_ascii")
    inference_timeout_s: float = Field(default=30.0, gt=0.0)
    max_tokens: int = Field(default=256, ge=32, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    retry_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_retries: int = Field(default=1, ge=0, le=3)

    redis_url: str | None = Field(default="redis://127.0.0.1:6379/0")
    cache_ttl_seconds: int = Field(default=86_400, ge=1)
    cache_key_prefix: str = Field(default="zugzwang:v1:zobrist:")

    rate_limit_rpm: int = Field(default=120, ge=1)


def _env_or(name: str, default: Any) -> Any:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    return val


def load_serving_settings(config_path: Path | None = None) -> ServingSettings:
    """Load serving settings from YAML file with environment variable overrides."""
    path = config_path or Path(os.getenv("ZUGZWANG_SERVING_CONFIG", "configs/serving.yaml"))
    raw: dict[str, Any] = {}
    if path.is_file():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    inf = raw.get("inference", {})
    cache = raw.get("cache", {})
    rl = raw.get("rate_limit", {})

    redis_url_raw = _env_or(
        "ZUGZWANG_REDIS_URL", cache.get("redis_url", "redis://127.0.0.1:6379/0")
    )
    redis_url = (
        None if str(redis_url_raw).lower() in {"none", "disabled", "memory"} else str(redis_url_raw)
    )

    return ServingSettings(
        inference_base_url=str(
            _env_or("ZUGZWANG_INFERENCE_BASE_URL", inf.get("base_url", "http://127.0.0.1:8080/v1"))
        ),
        inference_model=str(
            _env_or("ZUGZWANG_MODEL_ID", inf.get("model", "zugzwang-exp05-grpo-q4_k_m"))
        ),
        inference_api_key=os.getenv("ZUGZWANG_INFERENCE_API_KEY") or None,
        representation=_env_or(
            "ZUGZWANG_REPRESENTATION", inf.get("representation", "fen_plus_ascii")
        ),
        inference_timeout_s=float(
            _env_or("ZUGZWANG_INFERENCE_TIMEOUT_S", inf.get("timeout_s", 30.0))
        ),
        max_tokens=int(_env_or("ZUGZWANG_MAX_TOKENS", inf.get("max_tokens", 256))),
        temperature=float(_env_or("ZUGZWANG_TEMPERATURE", inf.get("temperature", 0.0))),
        retry_temperature=float(
            _env_or("ZUGZWANG_RETRY_TEMPERATURE", inf.get("retry_temperature", 0.2))
        ),
        max_retries=int(_env_or("ZUGZWANG_MAX_RETRIES", inf.get("max_retries", 1))),
        redis_url=redis_url,
        cache_ttl_seconds=int(
            _env_or("ZUGZWANG_CACHE_TTL_SECONDS", cache.get("ttl_seconds", 86_400))
        ),
        cache_key_prefix=str(
            _env_or("ZUGZWANG_CACHE_KEY_PREFIX", cache.get("key_prefix", "zugzwang:v1:zobrist:"))
        ),
        rate_limit_rpm=int(_env_or("ZUGZWANG_RATE_LIMIT_RPM", rl.get("requests_per_minute", 120))),
    )
