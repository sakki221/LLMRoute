"""Run the standard experiments and write results (JSON, Markdown summary, charts)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import Bench, split
from .evaluate import (
    Point,
    cost_for_quality,
    evaluate,
    gap_recovered,
    hull,
    pareto,
    quality_at_cost,
)
from .routers import (
    EmbedRidgeRouter,
    FallbackRouter,
    FixedRouter,
    HeuristicRouter,
    KNNRouter,
    LearnedRouter,
    OracleRouter,
    RandomRouter,
)

CHEAP = "gpt-3.5-turbo-1106"
STRONG = "gpt-4-1106-preview"


def _learned(train: Bench, pool: list[str] | None, seed: int) -> list:
    routers = [LearnedRouter(pool=pool)]
    if train.embeddings is not None:
        routers += [
            EmbedRidgeRouter(pool=pool),
            KNNRouter(pool=pool),
            FallbackRouter(LearnedRouter, pool=pool),
            FallbackRouter(KNNRouter, pool=pool),
        ]
    return [r.fit(train, seed=seed) for r in routers]


def run_split(bench: Bench, how: str, seed: int = 0) -> dict:
    train, test = split(bench, how=how, seed=seed)
    pair = [CHEAP, STRONG]

    pair_routers = [
        RandomRouter(CHEAP, STRONG, seed=seed),
        HeuristicRouter(CHEAP, STRONG),
        *_learned(train, pair, seed),
        OracleRouter(pool=pair),
    ]
    pair_points = [p for r in pair_routers for p in evaluate(r, test, strong=STRONG)]
    weak = evaluate(FixedRouter(CHEAP), test)[0]
    strong = evaluate(FixedRouter(STRONG), test)[0]

    pool_learned = _learned(train, None, seed)
    pool_routers = [*pool_learned, OracleRouter()]
    unfamiliar = {
        r.name: float(r.unfamiliar(test).mean())
        for r in pool_learned
        if isinstance(r, FallbackRouter)
    }
    fixed = [evaluate(FixedRouter(m), test)[0] for m in bench.models]
    pool_points = [p for r in pool_routers for p in evaluate(r, test)]

    return {
        "split": how,
        "seed": seed,
        "n_train": len(train),
        "n_test": len(test),
        "unfamiliar_share": unfamiliar,
        "test_tasks": (
            sorted(str(t) for t in set(test.tasks)) if how == "task" else "all (random 30%)"
        ),
        "pair": {
            "cheap": weak.as_dict(),
            "strong": strong.as_dict(),
            "points": [p.as_dict() for p in pair_points],
            "summary": _pair_summary(pair_points, weak, strong),
        },
        "pool": {
            "fixed": [p.as_dict() for p in fixed],
            "points": [p.as_dict() for p in pool_points],
            "summary": _pool_summary(pool_points, fixed, strong),
        },
    }


def _by_router(points: list[Point]) -> dict[str, list[Point]]:
    out: dict[str, list[Point]] = {}
    for p in points:
        out.setdefault(p.router, []).append(p)
    return out


def _pair_summary(points: list[Point], weak: Point, strong: Point) -> dict:
    half_budget = (weak.cost + strong.cost) / 2
    out = {}
    for name, pts in _by_router(points).items():
        hit = cost_for_quality(pts, weak.quality + 0.95 * (strong.quality - weak.quality))
        out[name] = {
            "gap_recovered_at_half_budget": gap_recovered(pts, weak, strong, half_budget),
            "cost_for_95pct_gap_vs_strong": (hit / strong.cost) if hit is not None else None,
        }
    return out


def _pool_summary(points: list[Point], fixed: list[Point], strong: Point) -> dict:
    # "Best value" single model: the best score among models costing at most 10% of the strong one.
    cheap_enough = [p for p in fixed if p.cost <= 0.1 * strong.cost]
    value = max(cheap_enough, key=lambda p: p.quality) if cheap_enough else None
    out = {
        "best_single_model": max(fixed, key=lambda p: p.quality).router,
        "fixed_frontier": [p.router for p in pareto(fixed)],
        "best_value_model": value.as_dict() if value else None,
    }
    for name, pts in _by_router(points).items():
        same = cost_for_quality(pts, strong.quality)
        near = cost_for_quality(pts, 0.95 * strong.quality)
        top = max(pts, key=lambda p: p.quality)
        at_value = quality_at_cost(pts, value.cost) if value else None
        out[name] = {
            "gain_over_best_value_at_its_cost": (
                at_value - value.quality if at_value is not None else None
            ),
            "best_quality": top.quality,
            "best_quality_cost_vs_strong": top.cost / strong.cost,
            "cost_to_match_strong_vs_strong": (same / strong.cost) if same is not None else None,
            "cost_for_95pct_strong_vs_strong": (near / strong.cost) if near is not None else None,
        }
    return out


def write_report(results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate(results)
    payload = {"runs": results, "summary": summary}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    first_seed = min(r["seed"] for r in results)
    for res in results:
        if res["seed"] == first_seed:
            _plot(res, out_dir / f"pareto_{res['split']}.png")
    (out_dir / "summary.md").write_text(_markdown(summary, results))


def aggregate(results: list[dict]) -> dict:
    """Mean and spread of every headline metric over seeds, per split and router.

    A metric that a router never reached in a run (None) is not averaged in; `reached`
    counts the runs where it was.
    """
    out: dict = {}
    for res in results:
        for section in ("pair", "pool"):
            for router, metrics in res[section]["summary"].items():
                if not isinstance(metrics, dict) or "router" in metrics:
                    continue
                for metric, value in metrics.items():
                    slot = out.setdefault(res["split"], {}).setdefault(section, {})
                    slot.setdefault(router, {}).setdefault(metric, []).append(value)
    for split_block in out.values():
        for section in split_block.values():
            for metrics in section.values():
                for metric, values in metrics.items():
                    got = [v for v in values if v is not None]
                    metrics[metric] = {
                        "mean": float(np.mean(got)) if got else None,
                        "std": float(np.std(got, ddof=1)) if len(got) > 1 else 0.0,
                        "reached": len(got),
                        "runs": len(values),
                    }
    return out


def _fmt(m: dict, pct: bool = True, signed: bool = False) -> str:
    if m["mean"] is None:
        return "not reached"
    scale, unit = (100, "%") if pct else (1, "")
    sign = "+" if signed else ""
    text = f"{scale * m['mean']:{sign}.0f}{unit} ± {scale * m['std']:.0f}"
    if not pct:
        text = f"{m['mean']:{sign}.3f} ± {m['std']:.3f}"
    if m["reached"] < m["runs"]:
        text += f" (reached in {m['reached']}/{m['runs']})"
    return text


def _markdown(summary: dict, results: list[dict]) -> str:
    seeds = sorted({r["seed"] for r in results})
    lines = [
        "# Router lab results",
        "",
        f"Mean ± standard deviation over {len(seeds)} seeds ({', '.join(map(str, seeds))}). "
        "Each seed draws a new train/test split; for the task split it holds out different "
        "task families.",
        "",
    ]
    for how, block in summary.items():
        lines += [f"## Split: {how}", ""]
        shares = [r["unfamiliar_share"] for r in results if r["split"] == how]
        if shares and shares[0]:
            vals = [v for d in shares for v in d.values()]
            lines += [
                f"Fallback routers marked {100 * np.mean(vals):.0f}% of test prompts as "
                f"unfamiliar on average (range {100 * min(vals):.0f}-{100 * max(vals):.0f}%).",
                "",
            ]
        if how == "task":
            for r in results:
                if r["split"] == "task":
                    lines.append(f"- seed {r['seed']}: test tasks {', '.join(r['test_tasks'])}")
            lines.append("")
        lines += [
            f"### Two models: {CHEAP} vs {STRONG}",
            "",
            "| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |",
            "| --- | --- | --- |",
        ]
        for name, m in block["pair"].items():
            lines.append(
                f"| {name} | {_fmt(m['gap_recovered_at_half_budget'])} "
                f"| {_fmt(m['cost_for_95pct_gap_vs_strong'])} |"
            )
        lines += [
            "",
            "### All 11 models",
            "",
            "Costs are relative to always using the strong model. The last column compares the "
            "router, at the same price, with the best single model costing at most 10% of the "
            "strong one (score points, 0 to 1 scale).",
            "",
            "| Router | Best quality | Cost to match strong | Cost for 95% of strong "
            "| Gain over best-value model at its price |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, m in block["pool"].items():
            lines.append(
                f"| {name} | {_fmt(m['best_quality'], pct=False)} "
                f"| {_fmt(m['cost_to_match_strong_vs_strong'])} "
                f"| {_fmt(m['cost_for_95pct_strong_vs_strong'])} "
                f"| {_fmt(m['gain_over_best_value_at_its_cost'], pct=False, signed=True)} |"
            )
        values = {
            r["pool"]["summary"]["best_value_model"]["router"]
            for r in results
            if r["split"] == how and r["pool"]["summary"]["best_value_model"]
        }
        lines += ["", f"Best-value model in these runs: {', '.join(sorted(values))}.", ""]
    return "\n".join(lines)


def _plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    colors = {
        "random mix": "#8a8f98",
        "heuristic (current llmroute)": "#d1495b",
        "learned (tf-idf + ridge)": "#2e6fdb",
        "learned (embeddings + ridge)": "#e09f1f",
        "learned (embeddings + kNN)": "#8e44ad",
        "learned (tf-idf + ridge + fallback)": "#17becf",
        "learned (embeddings + kNN + fallback)": "#111111",
        "oracle (upper bound)": "#2a9d5c",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for ax, key, title in (
        (axes[0], "pair", f"Two models: {CHEAP} / {STRONG}"),
        (axes[1], "pool", "All 11 models"),
    ):
        block = res[key]
        pts = [Point(**p) for p in block["points"]]
        for name, group in _by_router(pts).items():
            front = hull(group)
            style = "--" if name.startswith("oracle") else "-"
            ax.plot(
                [p.cost * 1000 for p in front],
                [p.quality for p in front],
                style,
                marker="o",
                ms=3,
                lw=1.8,
                color=colors.get(name, "#444"),
                label=name,
            )
        fixed = block["fixed"] if key == "pool" else [block["cheap"], block["strong"]]
        for f in fixed:
            ax.scatter(f["cost"] * 1000, f["quality"], s=22, color="#222", zorder=3)
            ax.annotate(
                f["router"].replace("always ", "").split("/")[-1],
                (f["cost"] * 1000, f["quality"]),
                fontsize=7,
                xytext=(4, -3),
                textcoords="offset points",
                color="#333",
            )
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Average cost per 1,000 prompts (USD, log scale)")
        ax.set_ylabel("Average score")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    split_name = "random split" if res["split"] == "random" else "held-out task types"
    fig.suptitle(
        f"RouterBench, test set ({split_name}, seed {res['seed']}): up and left is better",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_all(bench: Bench, out_dir: Path, seeds: list[int] | tuple[int, ...] = (0,)) -> list[dict]:
    results = [run_split(bench, how, seed=seed) for seed in seeds for how in ("random", "task")]
    write_report(results, out_dir)
    return results
