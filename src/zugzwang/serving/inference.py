"""Decoupled async OpenAI-compatible inference client (vLLM / llama.cpp)."""

from __future__ import annotations

import time
from typing import Protocol

import httpx


class InferenceError(RuntimeError):
    """Raised when the upstream inference server fails or returns an invalid payload."""


class AsyncInferenceClient(Protocol):
    """Protocol abstracting vLLM, llama.cpp, or test inference backends (FR-04)."""

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> tuple[str, float]: ...

    async def is_healthy(self) -> bool: ...

    async def close(self) -> None: ...


class OpenAIAsyncClient:
    """Async HTTP client with connection pooling for OpenAI-compatible chat endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_connections: int = 100,
        max_keepalive_connections: int = 20,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(timeout_s),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
            ),
        )

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> tuple[str, float]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        start = time.perf_counter()
        try:
            resp = await self._client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = str(data["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise InferenceError(f"Upstream inference error at {url}: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return content, elapsed_ms

    async def is_healthy(self) -> bool:
        """Check upstream readiness via /models (OpenAI standard) or root /health."""
        root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        for probe_url in (f"{root_url}/health", f"{self.base_url}/models"):
            try:
                resp = await self._client.get(probe_url, timeout=2.0)
                if resp.status_code == 200:
                    return True
            except httpx.HTTPError:
                continue
        return False

    async def close(self) -> None:
        await self._client.aclose()
