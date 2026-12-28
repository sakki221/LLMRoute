"""Calls the chosen model and falls back to the next candidate on failure.

Fallback is only possible before the first byte reaches the caller, so streaming
requests wait for the first chunk of each attempt before committing to it.
"""

from __future__ import annotations

import asyncio
import copy
import os
import re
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
# "Overloaded / temporarily down": worth one more try on the same model after a short pause.
OVERLOADED = {500, 502, 503, 504, 529}


class UpstreamError(Exception):
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None):
        super().__init__(f"upstream returned {status}")
        self.status = status
        self.body = body
        self.headers = headers or {}


class AllFailedError(Exception):
    def __init__(
        self, attempts: list[tuple[str, str]], rate_limit_waits: list[float] | None = None
    ):
        self.attempts = attempts
        self.rate_limit_waits = rate_limit_waits or []
        super().__init__("; ".join(f"{m}: {e}" for m, e in attempts))


@dataclass
class Result:
    model: ModelInfo
    fallbacks: int
    status: int
    body: dict[str, Any] | None = None  # non-streaming
    stream: AsyncIterator[bytes] | None = None  # streaming
    latency_s: float = 0.0


def retry_after_seconds(headers: dict[str, str]) -> float | None:
    """Seconds to wait from a 429's Retry-After (or a reset header), if it says."""
    h = {k.lower(): v for k, v in headers.items()}
    for key in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        v = h.get(key)
        if not v:
            continue
        v = v.strip()
        try:
            return float(v)
        except ValueError:
            pass
        # Groq style durations such as "2m59.56s" or "7.66s" or "120ms"
        total, ok = 0.0, False
        for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", v):
            total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
            ok = True
        if ok:
            return total
    return None


def build_request(m: ModelInfo, body: dict[str, Any]) -> tuple[str, dict[str, str], dict[str, Any]]:
    payload = copy.deepcopy(body)
    payload.pop("route", None)  # our own extension fields
    local_options = payload.pop("local_options", None)  # some hosted models reject these
    if m.local and isinstance(local_options, dict):
        payload.update(local_options)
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
        rate_limit_max_wait_s: float = 30.0,
        overload_retries: int = 1,
        overload_backoff_s: float = 1.5,
    ):
        self.client = client
        self.health = health
        self.timeout = timeout_s
        self.first_token_timeout = first_token_timeout_s
        self.rate_limit_max_wait = rate_limit_max_wait_s
        self.overload_retries = overload_retries
        self.overload_backoff = overload_backoff_s

    async def run(
        self, candidates: list[ModelInfo], body: dict[str, Any], max_attempts: int = 4
    ) -> Result:
        done = 0
        for round_ in range(3):
            try:
                return await self._run_once(candidates, body, max_attempts, start_n=done)
            except AllFailedError as e:
                # Every model said "too many requests". If the shortest wait is short, wait
                # and try again (up to twice) rather than failing the whole request.
                waits = e.rate_limit_waits
                if round_ == 2 or not waits or len(waits) < len(e.attempts):
                    raise
                wait = max(0.5, min(waits))  # a little slack: clocks and rounding differ
                if wait > self.rate_limit_max_wait:
                    raise
                done += len(e.attempts)
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    async def _run_once(
        self,
        candidates: list[ModelInfo],
        body: dict[str, Any],
        max_attempts: int = 4,
        start_n: int = 0,
    ) -> Result:
        stream = bool(body.get("stream"))
        attempts: list[tuple[str, str]] = []
        waits: list[float] = []
        for i, m in enumerate(candidates[:max_attempts]):
            n = start_n + i
            for t in range(1 + self.overload_retries):
                try:
                    return await self._attempt(m, body, n, stream)
                except UpstreamError as e:
                    if e.status not in RETRYABLE and e.status < 500:
                        raise
                    if e.status in OVERLOADED and t < self.overload_retries:
                        # "busy right now": often gone a second later, so try this model again
                        await asyncio.sleep(self.overload_backoff * (t + 1))
                        continue
                    if e.status == 429:
                        wait = retry_after_seconds(e.headers)
                        self.health.record_rate_limit(m.id, wait)
                        waits.append(wait if wait is not None else self.health.cooldown)
                        attempts.append((m.id, "HTTP 429 (too many requests)"))
                    else:
                        self.health.record_failure(m.id)
                        label = " (provider overloaded or down)" if e.status in OVERLOADED else ""
                        attempts.append((m.id, f"HTTP {e.status}{label}"))
                except (httpx.HTTPError, asyncio.TimeoutError, ValueError) as e:
                    self.health.record_failure(m.id)
                    attempts.append((m.id, type(e).__name__))
                break
        raise AllFailedError(attempts, waits)

    async def _attempt(self, m: ModelInfo, body: dict[str, Any], n: int, stream: bool) -> Result:
        url, headers, payload = build_request(m, body)
        start = time.monotonic()
        if stream:
            return await self._stream(m, url, headers, payload, n, start)
        r = await self.client.post(url, headers=headers, json=payload, timeout=self.timeout)
        if r.status_code >= 400:
            raise UpstreamError(r.status_code, r.content, dict(r.headers))
        lat = time.monotonic() - start
        self.health.record_success(m.id, lat)
        return Result(m, n, r.status_code, body=r.json(), latency_s=lat)

    async def _stream(
        self,
        m: ModelInfo,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        fallbacks: int,
        start: float,
    ) -> Result:
        # Ask for plain text, and decode anyway if the server compresses: the caller is not
        # told about any compression, so it must never receive compressed bytes.
        headers = {**headers, "Accept-Encoding": "identity"}
        req = self.client.build_request("POST", url, headers=headers, json=payload)
        resp = await self.client.send(req, stream=True)
        if resp.status_code >= 400:
            body = await resp.aread()
            await resp.aclose()
            raise UpstreamError(resp.status_code, body, dict(resp.headers))
        it = resp.aiter_bytes()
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
