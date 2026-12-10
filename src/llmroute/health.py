"""Tracks which models are failing and how fast they are."""

from __future__ import annotations

import time


class Health:
    def __init__(self, cooldown_seconds: float = 30.0, failure_threshold: int = 2):
        self.cooldown = cooldown_seconds
        self.threshold = failure_threshold
        self._failures: dict[str, int] = {}
        self._until: dict[str, float] = {}
        self._latency: dict[str, float] = {}

    def is_available(self, model_id: str) -> bool:
        return time.monotonic() >= self._until.get(model_id, 0.0)

    def record_success(self, model_id: str, latency_s: float) -> None:
        self._failures[model_id] = 0
        self._until.pop(model_id, None)
        prev = self._latency.get(model_id)
        self._latency[model_id] = latency_s if prev is None else 0.7 * prev + 0.3 * latency_s

    def record_failure(self, model_id: str) -> None:
        n = self._failures.get(model_id, 0) + 1
        self._failures[model_id] = n
        if n >= self.threshold:
            self._until[model_id] = time.monotonic() + self.cooldown

    def record_rate_limit(self, model_id: str, retry_after_s: float | None) -> None:
        """A 429: rest this model until the provider says it is ready again."""
        wait = retry_after_s if retry_after_s and retry_after_s > 0 else self.cooldown
        self._failures[model_id] = self._failures.get(model_id, 0) + 1
        self._until[model_id] = max(self._until.get(model_id, 0.0), time.monotonic() + wait)

    def seconds_until_available(self, model_id: str) -> float:
        return max(0.0, self._until.get(model_id, 0.0) - time.monotonic())

    def latency(self, model_id: str) -> float:
        return self._latency.get(model_id, 1.0)  # unknown models get a neutral guess

    def snapshot(self) -> dict[str, dict[str, float | int | bool]]:
        ids = set(self._failures) | set(self._latency)
        return {
            i: {
                "available": self.is_available(i),
                "recent_failures": self._failures.get(i, 0),
                "latency_s": round(self._latency.get(i, 0.0), 3),
            }
            for i in sorted(ids)
        }
