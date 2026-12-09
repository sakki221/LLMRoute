"""Run the standard experiments and write results (JSON, Markdown summary, charts)."""

from __future__ import annotations

import json
from pathlib import Path

from .data import Bench, split
from .evaluate import Point, cheapest_reaching, evaluate, gap_recovered, pareto
from .routers import FixedRouter, HeuristicRouter, LearnedRouter, OracleRouter, RandomRouter

CHEAP = "gpt-3.5-turbo-1106"
STRONG = "gpt-4-1106-preview"


def run_split(bench: Bench, how: str, seed: int = 0) -> dict:
    train, test = split(bench, how=how, seed=seed)
    pair = [CHEAP, STRONG]

    pair_routers = [
        RandomRouter(CHEAP, STRONG, seed=seed),
        HeuristicRouter(CHEAP, STRONG),
        LearnedRouter(pool=pair).fit(train),
        OracleRouter(pool=pair),
    ]
    pair_points = [p for r in pair_routers for p in evaluate(r, test, strong=STRONG)]
    weak = evaluate(FixedRouter(CHEAP), test)[0]
    strong = evaluate(FixedRouter(STRONG), test)[0]

    pool_routers = [LearnedRouter().fit(train), OracleRouter()]
    fixed = [evaluate(FixedRouter(m), test)[0] for m in bench.models]
    pool_points = [p for r in pool_routers for p in evaluate(r, test)]

    return {
        "split": how,
        "seed": seed,
        "n_train": len(train),
        "n_test": len(test),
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
        hit = cheapest_reaching(pts, weak.quality + 0.95 * (strong.quality - weak.quality))
        out[name] = {
            "gap_recovered_at_half_budget": gap_recovered(pts, weak, strong, half_budget),
            "cost_for_95pct_gap_vs_strong": (hit.cost / strong.cost) if hit else None,
            "strong_share_for_95pct_gap": hit.strong_share if hit else None,
        }
    return out


def _pool_summary(points: list[Point], fixed: list[Point], strong: Point) -> dict:
    out = {
        "best_single_model": max(fixed, key=lambda p: p.quality).router,
        "fixed_frontier": [p.router for p in pareto(fixed)],
    }
    for name, pts in _by_router(points).items():
        same = cheapest_reaching(pts, strong.quality)
        near = cheapest_reaching(pts, 0.95 * strong.quality)
        top = max(pts, key=lambda p: p.quality)
        out[name] = {
            "best_quality": top.quality,
            "best_quality_cost_vs_strong": top.cost / strong.cost,
            "cost_to_match_strong_vs_strong": (same.cost / strong.cost) if same else None,
            "cost_for_95pct_strong_vs_strong": (near.cost / strong.cost) if near else None,
        }
    return out


def write_report(results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    for res in results:
        _plot(res, out_dir / f"pareto_{res['split']}.png")
    (out_dir / "summary.md").write_text(_markdown(results))


def _pct(x: float | None) -> str:
    return "not reached" if x is None else f"{100 * x:.0f}%"


def _markdown(results: list[dict]) -> str:
    lines = ["# Router lab results", ""]
    for res in results:
        lines += [
            f"## Split: {res['split']} (train {res['n_train']}, test {res['n_test']})",
            "",
            f"Test tasks: {res['test_tasks']}",
            "",
            f"### Two models: {CHEAP} vs {STRONG}",
            "",
            "| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |",
            "| --- | --- | --- |",
        ]
        for name, s in res["pair"]["summary"].items():
            lines.append(
                f"| {name} | {_pct(s['gap_recovered_at_half_budget'])} "
                f"| {_pct(s['cost_for_95pct_gap_vs_strong'])} |"
            )
        ps = res["pool"]["summary"]
        lines += [
            "",
            "### All 11 models",
            "",
            f"Best single model: {ps['best_single_model']}. "
            f"Single models on the cost/quality frontier: {', '.join(ps['fixed_frontier'])}.",
            "",
            "| Router | Best quality | Its cost (vs always strong) | Cost to match strong | "
            "Cost for 95% of strong |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, s in ps.items():
            if not isinstance(s, dict):
                continue
            lines.append(
                f"| {name} | {s['best_quality']:.3f} | {_pct(s['best_quality_cost_vs_strong'])} "
                f"| {_pct(s['cost_to_match_strong_vs_strong'])} "
                f"| {_pct(s['cost_for_95pct_strong_vs_strong'])} |"
            )
        lines.append("")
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
            front = pareto(group)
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
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    split_name = "random split" if res["split"] == "random" else "held-out task types"
    fig.suptitle(f"RouterBench, test set ({split_name}): up and left is better", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_all(bench: Bench, out_dir: Path, seed: int = 0) -> list[dict]:
    results = [run_split(bench, how, seed=seed) for how in ("random", "task")]
    write_report(results, out_dir)
    return results


