"""Calls the chosen model and falls back to the next candidate on failure.

Fallback is only possible before the first byte reaches the caller, so streaming
requests wait for the first chunk of each attempt before committing to it.
"""

from __future__ import annotations

import asyncio
import copy
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from .health import Health
from .models import ModelInfo

# Statuses where trying another model can help. 400/422 usually mean the request
# itself is bad, which would fail everywhere, so those go straight back to the caller.
RETRYABLE = {401, 403, 404, 408, 409, 429, 500, 502, 503, 504, 529}


class UpstreamError(Exception):
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None):
        super().__init__(f"upstream returned {status}")
        self.status = status
        self.body = body
        self.headers = headers or {}


class AllFailedError(Exception):
    def __init__(self, attempts: list[tuple[str, str]]):
        self.attempts = attempts
        super().__init__("; ".join(f"{m}: {e}" for m, e in attempts))


@dataclass
class Result:
    model: ModelInfo
    fallbacks: int
    status: int
    body: dict[str, Any] | None = None  # non-streaming
    stream: AsyncIterator[bytes] | None = None  # streaming
    latency_s: float = 0.0


def build_request(m: ModelInfo, body: dict[str, Any]) -> tuple[str, dict[str, str], dict[str, Any]]:
    payload = copy.deepcopy(body)
    payload.pop("route", None)  # our own extension field
    payload["model"] = m.name
    headers = {"Content-Type": "application/json"}
    if m.api_key_env:
        key = os.environ.get(m.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
    return f"{m.base_url.rstrip('/')}/chat/completions", headers, payload


class Executor:
    def __init__(
        self,
        client: httpx.AsyncClient,
        health: Health,
        timeout_s: float = 120.0,
        first_token_timeout_s: float = 30.0,
    ):
        self.client = client
        self.health = health
        self.timeout = timeout_s
        self.first_token_timeout = first_token_timeout_s

    async def run(
        self, candidates: list[ModelInfo], body: dict[str, Any], max_attempts: int = 4
    ) -> Result:
        stream = bool(body.get("stream"))
        attempts: list[tuple[str, str]] = []
        for n, m in enumerate(candidates[:max_attempts]):
            url, headers, payload = build_request(m, body)
            start = time.monotonic()
            try:
                if stream:
                    return await self._stream(m, url, headers, payload, n, start)
                r = await self.client.post(url, headers=headers, json=payload, timeout=self.timeout)
                if r.status_code in RETRYABLE or r.status_code >= 500:
                    raise UpstreamError(r.status_code, r.content)
                if r.status_code >= 400:
                    # the request itself is the problem: do not penalise the model
                    raise UpstreamError(r.status_code, r.content, dict(r.headers))
                lat = time.monotonic() - start
                self.health.record_success(m.id, lat)
                return Result(m, n, r.status_code, body=r.json(), latency_s=lat)
            except UpstreamError as e:
                if e.status not in RETRYABLE and e.status < 500:
                    raise
                self.health.record_failure(m.id)
                attempts.append((m.id, f"HTTP {e.status}"))
            except (httpx.HTTPError, asyncio.TimeoutError, ValueError) as e:
                self.health.record_failure(m.id)
                attempts.append((m.id, type(e).__name__))
        raise AllFailedError(attempts)

    async def _stream(
        self,
        m: ModelInfo,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        fallbacks: int,
        start: float,
    ) -> Result:
        req = self.client.build_request("POST", url, headers=headers, json=payload)
        resp = await self.client.send(req, stream=True)
        if resp.status_code >= 400:
            body = await resp.aread()
            await resp.aclose()
            raise UpstreamError(resp.status_code, body, dict(resp.headers))
        it = resp.aiter_raw()
        try:
            first = await asyncio.wait_for(it.__anext__(), timeout=self.first_token_timeout)
        except StopAsyncIteration:
            first = b""
        except BaseException:
            await resp.aclose()
            raise
        lat = time.monotonic() - start
        self.health.record_success(m.id, lat)

        async def gen() -> AsyncIterator[bytes]:
            try:
                if first:
                    yield first
                async for chunk in it:
                    yield chunk
            finally:
                await resp.aclose()

        return Result(m, fallbacks, resp.status_code, stream=gen(), latency_s=lat)
