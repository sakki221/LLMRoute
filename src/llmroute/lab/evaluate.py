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


def hull(points: list[Point]) -> list[Point]:
    """Upper concave envelope of the points, sorted by cost.

    Any two settings of a router can be mixed by sending each prompt to one or the other at
    random, which reaches every point on the straight line between them. So what a router
    can achieve at a given budget is this envelope, not just its individual settings. Using
    it for every router keeps the comparison fair to routers whose settings are far apart.
    """
    out: list[Point] = []
    for p in pareto(points):
        while len(out) >= 2:
            a, b = out[-2], out[-1]
            # drop b if it sits on or below the line from a to p
            if (b.quality - a.quality) * (p.cost - a.cost) <= (p.quality - a.quality) * (
                b.cost - a.cost
            ):
                out.pop()
            else:
                break
        out.append(p)
    return out


def quality_at_cost(points: list[Point], budget: float) -> float | None:
    """Best quality reachable spending at most `budget` per prompt (on the envelope)."""
    env = hull(points)
    if not env or budget < env[0].cost - 1e-15:
        return None
    for a, b in zip(env, env[1:], strict=False):
        if a.cost <= budget <= b.cost:
            t = 0.0 if b.cost == a.cost else (budget - a.cost) / (b.cost - a.cost)
            return a.quality + t * (b.quality - a.quality)
    return env[-1].quality


def cost_for_quality(points: list[Point], target: float) -> float | None:
    """Lowest cost per prompt that reaches quality `target` (on the envelope), or None."""
    env = hull(points)
    if not env or target > env[-1].quality + 1e-12:
        return None
    if target <= env[0].quality:
        return env[0].cost
    for a, b in zip(env, env[1:], strict=False):
        if a.quality <= target <= b.quality:
            t = (target - a.quality) / (b.quality - a.quality)
            return a.cost + t * (b.cost - a.cost)
    return None


def cheapest_reaching(points: list[Point], target: float) -> Point | None:
    """The cheapest single setting whose quality is at least `target`, or None."""
    ok = [p for p in points if p.quality >= target - 1e-12]
    return min(ok, key=lambda p: p.cost) if ok else None


def gap_recovered(points: list[Point], weak: Point, strong: Point, budget: float) -> float | None:
    """Share of the weak-to-strong quality gap won while spending at most `budget`.

    Same idea as RouteLLM's PGR: 0 means no better than the cheap model, 1 means as good as
    the strong one.
    """
    q = quality_at_cost(points, budget)
    gap = strong.quality - weak.quality
    if q is None or gap <= 0:
        return None
    return (q - weak.quality) / gap
