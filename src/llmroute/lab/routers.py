"""Routing strategies. Each one turns a set of prompts into a choice of model per prompt.

Every router exposes `choices(bench)`: a list of (setting label, model index per prompt).
Routers with a knob (how much to pay for quality) return one entry per knob setting, which
traces a cost vs quality curve. Fixed choices return a single entry.
"""

from __future__ import annotations

import numpy as np

from ..features import inspect_request
from .data import Bench

Choice = tuple[str, np.ndarray]


class Router:
    name = "router"

    def fit(self, train: Bench) -> Router:
        return self

    def choices(self, bench: Bench) -> list[Choice]:
        raise NotImplementedError


class FixedRouter(Router):
    """Always the same model. The 'no routing' baseline."""

    def __init__(self, model: str):
        self.model = model
        self.name = f"always {model}"

    def choices(self, bench: Bench) -> list[Choice]:
        j = bench.models.index(self.model)
        return [("", np.full(len(bench), j))]


class RandomRouter(Router):
    """Send a random share p of prompts to the strong model. Any smart router must beat this."""

    name = "random mix"

    def __init__(self, cheap: str, strong: str, steps: int = 11, seed: int = 0):
        self.cheap, self.strong, self.steps, self.seed = cheap, strong, steps, seed

    def choices(self, bench: Bench) -> list[Choice]:
        rng = np.random.default_rng(self.seed)
        u = rng.random(len(bench))
        c, s = bench.models.index(self.cheap), bench.models.index(self.strong)
        return [
            (f"p={p:.1f}", np.where(u < p, s, c)) for p in np.linspace(0, 1, self.steps)
        ]


class OracleRouter(Router):
    """Cheats by looking at the answers. Shows the best any router could possibly do."""

    name = "oracle (upper bound)"

    def __init__(self, pool: list[str] | None = None, lams: np.ndarray | None = None):
        self.pool = pool
        self.lams = lams if lams is not None else _default_lams()

    def choices(self, bench: Bench) -> list[Choice]:
        cols = _pool_cols(bench, self.pool)
        q, c = bench.quality[:, cols], bench.cost[:, cols]
        return [(f"lam={lam:g}", cols[_pick(q, c, lam)]) for lam in self.lams]


class HeuristicRouter(Router):
    """The router llmroute ships today: keyword/length difficulty score, no learning.

    Prompts whose difficulty score is above a threshold go to the strong model, the rest to
    the cheap one. Sweeping the threshold traces a curve.
    """

    name = "heuristic (current llmroute)"

    def __init__(self, cheap: str, strong: str):
        self.cheap, self.strong = cheap, strong

    @staticmethod
    def scores(prompts: list[str]) -> np.ndarray:
        return np.array(
            [
                inspect_request({"messages": [{"role": "user", "content": p}]}, []).score
                for p in prompts
            ]
        )

    def choices(self, bench: Bench) -> list[Choice]:
        c, s = bench.models.index(self.cheap), bench.models.index(self.strong)
        score = self.scores(bench.prompts)
        cuts = np.unique(np.quantile(score, np.linspace(0, 1, 21)))
        out = [("all cheap", np.full(len(bench), c))]
        out += [(f"score>{t:.2f}", np.where(score > t, s, c)) for t in cuts[::-1]]
        out.append(("all strong", np.full(len(bench), s)))
        return out


class LearnedRouter(Router):
    """Predict each model's score from the prompt text, then trade quality against cost.

    Text -> TF-IDF word features -> one ridge regression per model predicting its score.
    The ridge strength is picked on a validation slice of the training data (never the test
    set). Cost per model is predicted from prompt length. For a price knob lam, pick the
    model with the best  predicted_quality - lam * predicted_cost.
    """

    name = "learned (tf-idf + ridge)"
    alphas = (1.0, 3.0, 10.0, 30.0, 100.0)

    def __init__(self, pool: list[str] | None = None, lams: np.ndarray | None = None):
        self.pool = pool
        self.lams = lams if lams is not None else _default_lams()

    def fit(self, train: Bench, seed: int = 0) -> LearnedRouter:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LinearRegression

        self.cols = _pool_cols(train, self.pool)
        self.vec = TfidfVectorizer(
            max_features=50_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )
        x = self.vec.fit_transform(train.prompts)
        y = train.quality[:, self.cols]
        self.alpha = self._pick_alpha(x, y, seed)
        self.quality_models = [_ridge(self.alpha).fit(x, y[:, k]) for k in range(len(self.cols))]
        lengths = _lengths(train.prompts)
        self.cost_models = [
            LinearRegression().fit(lengths, train.cost[:, j]) for j in self.cols
        ]
        return self

    def _pick_alpha(self, x, y: np.ndarray, seed: int) -> float:
        """Choose the ridge strength by mean squared error on 20% of the training rows."""
        rng = np.random.default_rng(seed)
        idx = rng.permutation(x.shape[0])
        cut = int(0.8 * len(idx))
        fit_rows, val_rows = idx[:cut], idx[cut:]
        errors = {}
        for a in self.alphas:
            pred = np.column_stack(
                [_ridge(a).fit(x[fit_rows], y[fit_rows, k]).predict(x[val_rows])
                 for k in range(y.shape[1])]
            )
            errors[a] = float(((pred - y[val_rows]) ** 2).mean())
        return min(errors, key=errors.get)

    def predict(self, prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        x = self.vec.transform(prompts)
        q = np.column_stack([m.predict(x) for m in self.quality_models])
        lengths = _lengths(prompts)
        c = np.column_stack([m.predict(lengths) for m in self.cost_models]).clip(min=1e-7)
        return q, c

    def choices(self, bench: Bench) -> list[Choice]:
        q, c = self.predict(bench.prompts)
        return [(f"lam={lam:g}", self.cols[_pick(q, c, lam)]) for lam in self.lams]


def _ridge(alpha: float):
    from sklearn.linear_model import Ridge

    return Ridge(alpha=alpha)


def _default_lams() -> np.ndarray:
    # Quality points we'd give up to save $1 per prompt. 0 = quality at any price.
    return np.concatenate([[0.0], np.geomspace(1, 1e5, 41)])


def _pool_cols(bench: Bench, pool: list[str] | None) -> np.ndarray:
    names = pool if pool else bench.models
    return np.array([bench.models.index(m) for m in names])


def _pick(q: np.ndarray, c: np.ndarray, lam: float) -> np.ndarray:
    """Index of the best quality-minus-price per row; ties go to the cheaper model."""
    value = q - lam * c
    best = value.max(axis=1, keepdims=True)
    tied = np.isclose(value, best)
    return np.where(tied, c, np.inf).argmin(axis=1)


def _lengths(prompts: list[str]) -> np.ndarray:
    return np.array([[len(p)] for p in prompts], dtype=float)
