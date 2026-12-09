"""Load RouterBench into a compact matrix form.

RouterBench (Martian, 2024) has ~36k prompts from standard benchmarks (MMLU, GSM8K,
HellaSwag, MBPP, MT-Bench, ...) and, for each of 11 models, the score it got and what it
cost. We turn it into two matrices, quality[n, m] and cost[n, m], plus the prompt text.
"""

from __future__ import annotations

import ast
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROUTERBENCH_URL = (
    "https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl"
)
DEFAULT_CACHE = Path.home() / ".cache" / "llmroute"

# The upstream file is a pandas pickle. Unpickling can run arbitrary code, so we only
# allow the handful of pandas/numpy constructors a DataFrame needs and refuse anything else.
_PICKLE_ALLOW = {
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "slice"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):  # noqa: D401
        if (module, name) not in _PICKLE_ALLOW:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from the dataset")
        if module.startswith("numpy.core"):  # numpy 2 renamed numpy.core to numpy._core
            try:
                return super().find_class(module.replace("numpy.core", "numpy._core"), name)
            except (ImportError, AttributeError):
                pass
        return super().find_class(module, name)


@dataclass
class Bench:
    """One benchmark in matrix form. Row i is a prompt, column j is a model."""

    prompts: list[str]
    tasks: np.ndarray  # task family per prompt, e.g. "mmlu", "grade-school-math"
    models: list[str]
    quality: np.ndarray  # [n, m] score in 0..1
    cost: np.ndarray  # [n, m] USD for that model to answer that prompt
    embeddings: np.ndarray | None = None  # [n, d] unit-length sentence embeddings, optional

    def __len__(self) -> int:
        return len(self.prompts)

    def subset(self, rows: np.ndarray) -> Bench:
        return Bench(
            prompts=[self.prompts[i] for i in rows],
            tasks=self.tasks[rows],
            models=list(self.models),
            quality=self.quality[rows],
            cost=self.cost[rows],
            embeddings=None if self.embeddings is None else self.embeddings[rows],
        )


def _prompt_text(raw: object) -> str:
    """RouterBench stores prompts as the repr of a Python list of strings."""
    if isinstance(raw, str) and raw.startswith("["):
        try:
            parts = ast.literal_eval(raw)
            if isinstance(parts, list):
                return "\n".join(str(p) for p in parts)
        except (ValueError, SyntaxError):
            pass
    return str(raw)


def task_family(eval_name: str) -> str:
    """Group sub-benchmarks: 'mmlu-professional-law' -> 'mmlu'."""
    for prefix in ("mmlu", "chinese", "arc", "grade-school-math", "hellaswag", "winogrande"):
        if eval_name.lower().startswith(prefix):
            return prefix
    return eval_name


def from_frame(df) -> Bench:
    """Build a Bench from a RouterBench-shaped DataFrame."""
    models = sorted(c[: -len("|total_cost")] for c in df.columns if c.endswith("|total_cost"))
    quality = df[models].to_numpy(dtype=float).clip(0.0, 1.0)
    cost = df[[f"{m}|total_cost" for m in models]].to_numpy(dtype=float)
    keep = ~(np.isnan(quality).any(axis=1) | np.isnan(cost).any(axis=1))
    df = df[keep]
    return Bench(
        prompts=[_prompt_text(p) for p in df["prompt"]],
        tasks=np.array([task_family(str(e)) for e in df["eval_name"]]),
        models=models,
        quality=quality[keep],
        cost=cost[keep],
    )


def download(url: str = ROUTERBENCH_URL, cache_dir: Path = DEFAULT_CACHE) -> Path:
    import httpx

    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / url.rsplit("/", 1)[-1]
    if dest.exists():
        return dest
    tmp = dest.with_suffix(".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_bytes():
                fh.write(chunk)
    tmp.rename(dest)
    return dest


def load_routerbench(path: Path | None = None, cache_dir: Path = DEFAULT_CACHE) -> Bench:
    """Load RouterBench (0-shot). Downloads ~100 MB once, then reads a parquet cache."""
    import pandas as pd

    parquet = cache_dir / "routerbench_0shot.parquet"
    if path is None and parquet.exists():
        return from_frame(pd.read_parquet(parquet))
    src = Path(path) if path else download(cache_dir=cache_dir)
    if src.suffix == ".parquet":
        return from_frame(pd.read_parquet(src))
    with src.open("rb") as fh:
        df = _SafeUnpickler(fh).load()
    if path is None:
        df.to_parquet(parquet)
    return from_frame(df)


def split(
    bench: Bench, how: str = "random", test_frac: float = 0.3, seed: int = 0
) -> tuple[Bench, Bench]:
    """Train/test split.

    random: prompts shuffled; train and test share task types (in-distribution).
    task:   whole task families held out, so the router is tested on kinds of prompts
            it never saw (out-of-distribution). This is the harder, more honest test.
    """
    rng = np.random.default_rng(seed)
    n = len(bench)
    if how == "random":
        order = rng.permutation(n)
        cut = int(n * (1 - test_frac))
        return bench.subset(np.sort(order[:cut])), bench.subset(np.sort(order[cut:]))
    if how == "task":
        fams = np.array(sorted(set(bench.tasks)))
        rng.shuffle(fams)
        test_fams: set[str] = set()
        target = n * test_frac
        count = 0
        for fam in fams:  # add whole families until ~test_frac of prompts are held out
            size = int((bench.tasks == fam).sum())
            if count + size > target * 1.5 and count > 0:
                continue
            test_fams.add(fam)
            count += size
            if count >= target:
                break
        is_test = np.isin(bench.tasks, list(test_fams))
        return bench.subset(np.where(~is_test)[0]), bench.subset(np.where(is_test)[0])
    raise ValueError(f"unknown split {how!r}; use 'random' or 'task'")
