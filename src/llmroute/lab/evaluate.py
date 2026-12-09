"""Score routers: average quality and average cost on a test set, plus summary numbers."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .data import Bench
from .routers import Router


@dataclass
class Point:
    router: str
    setting: str
    quality: float  # mean score over test prompts, 0..1
    cost: float  # mean USD per prompt
    strong_share: float | None = None  # share of prompts sent to the strong model, if any

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate(router: Router, test: Bench, strong: str | None = None) -> list[Point]:
    rows = np.arange(len(test))
    s = test.models.index(strong) if strong else None
    out = []
    for setting, picks in router.choices(test):
        out.append(
            Point(
                router=router.name,
                setting=setting,
                quality=float(test.quality[rows, picks].mean()),
                cost=float(test.cost[rows, picks].mean()),
                strong_share=float((picks == s).mean()) if s is not None else None,
            )
        )
    return out


def pareto(points: list[Point]) -> list[Point]:
    """Points no other point beats on both cost and quality, sorted by cost."""
    best: list[Point] = []
    for p in sorted(points, key=lambda p: (p.cost, -p.quality)):
        if not best or p.quality > best[-1].quality + 1e-12:
            best.append(p)
    return best


def cheapest_reaching(points: list[Point], target: float) -> Point | None:
    """The cheapest setting whose quality is at least `target`, or None."""
    ok = [p for p in points if p.quality >= target - 1e-12]
    return min(ok, key=lambda p: p.cost) if ok else None


def gap_recovered(points: list[Point], weak: Point, strong: Point, budget: float) -> float | None:
    """Best share of the weak-to-strong quality gap won while spending at most `budget`.

    Same idea as RouteLLM's PGR: 0 means no better than the cheap model, 1 means as good as
    the strong one.
    """
    ok = [p for p in points if p.cost <= budget + 1e-12]
    gap = strong.quality - weak.quality
    if not ok or gap <= 0:
        return None
    return (max(p.quality for p in ok) - weak.quality) / gap
