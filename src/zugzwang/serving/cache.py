"""Async Zobrist hash caching layer backed by Redis with graceful degradation."""

from __future__ import annotations

import logging
import time
from typing import Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

from zugzwang.schema import TacticalAnalysis

logger = logging.getLogger(__name__)


class AnalysisCache(Protocol):
    """Protocol for async Zobrist-keyed TacticalAnalysis caches."""

    async def get(self, zobrist_hash: str) -> TacticalAnalysis | None: ...

    async def set(self, zobrist_hash: str, analysis: TacticalAnalysis) -> None: ...

    async def ping(self) -> bool: ...

    async def close(self) -> None: ...


class RedisZobristCache:
    """Redis-backed async cache keyed by canonical 64-bit Polyglot Zobrist hashes."""

    def __init__(
        self,
        redis_url: str,
        *,
        ttl_seconds: int = 86_400,
        key_prefix: str = "zugzwang:v1:zobrist:",
    ) -> None:
        self._client: Redis = Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        self._ttl_seconds = ttl_seconds
        self._key_prefix = key_prefix

    def _key(self, zobrist_hash: str) -> str:
        return f"{self._key_prefix}{zobrist_hash}"

    async def get(self, zobrist_hash: str) -> TacticalAnalysis | None:
        try:
            payload = await self._client.get(self._key(zobrist_hash))
        except RedisError as exc:
            logger.warning("Redis GET failed for %s: %s", zobrist_hash, exc)
            return None
        if not payload:
            return None
        try:
            return TacticalAnalysis.model_validate_json(payload)
        except Exception as exc:
            logger.warning("Corrupt cached JSON for %s, ignoring: %s", zobrist_hash, exc)
            return None

    async def set(self, zobrist_hash: str, analysis: TacticalAnalysis) -> None:
        try:
            await self._client.set(
                self._key(zobrist_hash),
                analysis.model_dump_json(),
                ex=self._ttl_seconds,
            )
        except RedisError as exc:
            logger.warning("Redis SET failed for %s: %s", zobrist_hash, exc)

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except RedisError:
            return False

    async def close(self) -> None:
        await self._client.aclose()


class InMemoryZobristCache:
    """In-memory TTL Zobrist cache for local testing and unit tests without Redis."""

    def __init__(self, *, ttl_seconds: int = 86_400) -> None:
        self._ttl_seconds = ttl_seconds
        self._store: dict[str, tuple[float, str]] = {}

    async def get(self, zobrist_hash: str) -> TacticalAnalysis | None:
        item = self._store.get(zobrist_hash)
        if item is None:
            return None
        expires_at, payload = item
        if time.monotonic() >= expires_at:
            self._store.pop(zobrist_hash, None)
            return None
        return TacticalAnalysis.model_validate_json(payload)

    async def set(self, zobrist_hash: str, analysis: TacticalAnalysis) -> None:
        self._store[zobrist_hash] = (
            time.monotonic() + self._ttl_seconds,
            analysis.model_dump_json(),
        )

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        self._store.clear()
