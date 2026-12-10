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


class PredictiveRouter(Router):
    """Predict each model's score for a prompt, then trade quality against cost.

    Subclasses decide how quality is predicted. Cost per model is predicted from prompt
    length. For a price knob lam, pick the model with the best
    predicted_quality - lam * predicted_cost. Any hyperparameter is picked on a validation
    slice of the training data, never on the test set.
    """

    def __init__(self, pool: list[str] | None = None, lams: np.ndarray | None = None):
        self.pool = pool
        self.lams = lams if lams is not None else _default_lams()

    def fit(self, train: Bench, seed: int = 0) -> PredictiveRouter:
        from sklearn.linear_model import LinearRegression

        self.cols = _pool_cols(train, self.pool)
        self.seed = seed
        self._fit_quality(train, train.quality[:, self.cols])
        lengths = _lengths(train.prompts)
        self.cost_models = [LinearRegression().fit(lengths, train.cost[:, j]) for j in self.cols]
        return self

    def _fit_quality(self, train: Bench, y: np.ndarray) -> None:
        raise NotImplementedError

    def _predict_quality(self, bench: Bench) -> np.ndarray:
        raise NotImplementedError

    def predict(self, bench: Bench) -> tuple[np.ndarray, np.ndarray]:
        q = self._predict_quality(bench)
        lengths = _lengths(bench.prompts)
        c = np.column_stack([m.predict(lengths) for m in self.cost_models]).clip(min=1e-7)
        return q, c

    def choices(self, bench: Bench) -> list[Choice]:
        q, c = self.predict(bench)
        return [(f"lam={lam:g}", self.cols[_pick(q, c, lam)]) for lam in self.lams]

    def _validation_rows(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        idx = np.random.default_rng(self.seed).permutation(n)
        cut = int(0.8 * n)
        return idx[:cut], idx[cut:]


class LearnedRouter(PredictiveRouter):
    """TF-IDF word features of the prompt, one ridge regression per model."""

    name = "learned (tf-idf + ridge)"
    alphas = (1.0, 3.0, 10.0, 30.0, 100.0)

    def _fit_quality(self, train: Bench, y: np.ndarray) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(
            max_features=50_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )
        x = self.vec.fit_transform(train.prompts)
        self.alpha = _pick_alpha(x, y, self.alphas, *self._validation_rows(x.shape[0]))
        self.quality_models = [_ridge(self.alpha).fit(x, y[:, k]) for k in range(y.shape[1])]

    def _predict_quality(self, bench: Bench) -> np.ndarray:
        x = self.vec.transform(bench.prompts)
        return np.column_stack([m.predict(x) for m in self.quality_models])


class EmbedRidgeRouter(PredictiveRouter):
    """Sentence embeddings of the prompt (meaning, not exact words), one ridge per model."""

    name = "learned (embeddings + ridge)"
    alphas = (0.1, 1.0, 10.0, 100.0)

    def _fit_quality(self, train: Bench, y: np.ndarray) -> None:
        x = _need_embeddings(train)
        self.alpha = _pick_alpha(x, y, self.alphas, *self._validation_rows(len(x)))
        self.quality_models = [_ridge(self.alpha).fit(x, y[:, k]) for k in range(y.shape[1])]

    def _predict_quality(self, bench: Bench) -> np.ndarray:
        x = _need_embeddings(bench)
        return np.column_stack([m.predict(x) for m in self.quality_models])


class KNNRouter(PredictiveRouter):
    """Find the k most similar training prompts; a model's predicted score is its average
    score on those neighbours. Easy to explain: "models that did well on prompts like this"."""

    name = "learned (embeddings + kNN)"
    ks = (10, 25, 50, 100, 200)

    def _fit_quality(self, train: Bench, y: np.ndarray) -> None:
        x = _need_embeddings(train)
        fit_rows, val_rows = self._validation_rows(len(x))
        errors = {}
        for k in self.ks:
            pred = _knn_predict(x[fit_rows], y[fit_rows], x[val_rows], k)
            errors[k] = float(((pred - y[val_rows]) ** 2).mean())
        self.k = min(errors, key=errors.get)
        self.x, self.y = x, y

    def _predict_quality(self, bench: Bench) -> np.ndarray:
        return _knn_predict(self.x, self.y, _need_embeddings(bench), self.k)


class FallbackRouter(PredictiveRouter):
    """A learned router that knows when it is out of its depth.

    For each prompt, measure how familiar it is: the average cosine similarity to its 10
    nearest training prompts. If that is lower than all but `quantile` of ordinary
    (in-distribution) validation prompts, don't trust the learned prediction; send the prompt
    to the best single model for the current price knob instead, i.e. the model with the best
    average score - lam x average cost on the training data. Familiar prompts are routed by
    the wrapped learned router as usual.

    The threshold is set from training data only, so the router never sees the test tasks.
    """

    def __init__(
        self,
        base: type[PredictiveRouter] | None = None,
        quantile: float = 0.05,
        pool: list[str] | None = None,
        lams: np.ndarray | None = None,
    ):
        super().__init__(pool=pool, lams=lams)
        self.base_cls = base or KNNRouter
        self.quantile = quantile
        self.name = f"{self.base_cls.name.removesuffix(')')} + fallback)"

    def fit(self, train: Bench, seed: int = 0) -> FallbackRouter:
        self.base = self.base_cls(pool=self.pool, lams=self.lams).fit(train, seed=seed)
        self.cols = self.base.cols
        x = _need_embeddings(train)
        fit_rows, val_rows = self.base._validation_rows(len(x))
        familiarity = _familiarity(x[val_rows], x[fit_rows])
        self.threshold = float(np.quantile(familiarity, self.quantile))
        self.x_train = x
        self.mean_q = train.quality[:, self.cols].mean(axis=0)
        self.mean_c = train.cost[:, self.cols].mean(axis=0)
        return self

    def unfamiliar(self, bench: Bench) -> np.ndarray:
        return _familiarity(_need_embeddings(bench), self.x_train) < self.threshold

    def choices(self, bench: Bench) -> list[Choice]:
        q, c = self.base.predict(bench)
        away = self.unfamiliar(bench)
        out = []
        for lam in self.lams:
            picks = self.cols[_pick(q, c, lam)]
            fallback = self.cols[int(np.argmax(self.mean_q - lam * self.mean_c))]
            out.append((f"lam={lam:g}", np.where(away, fallback, picks)))
        return out


def _familiarity(x_query: np.ndarray, x_train: np.ndarray, k: int = 10, batch: int = 2048):
    """Mean cosine similarity of each query to its k nearest training prompts."""
    out = np.empty(len(x_query))
    for start in range(0, len(x_query), batch):
        sims = x_query[start : start + batch] @ x_train.T
        top = -np.partition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
        out[start : start + batch] = top.mean(axis=1)
    return out


def _knn_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_query: np.ndarray, k: int, batch: int = 2048
) -> np.ndarray:
    """Mean neighbour score per model. Embeddings are unit length, so dot = cosine."""
    out = np.empty((len(x_query), y_train.shape[1]))
    for start in range(0, len(x_query), batch):
        sims = x_query[start : start + batch] @ x_train.T
        top = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
        out[start : start + batch] = y_train[top].mean(axis=1)
    return out


def _need_embeddings(bench: Bench) -> np.ndarray:
    if bench.embeddings is None:
        raise ValueError("this router needs embeddings: call lab.embed.attach_embeddings first")
    return bench.embeddings


def _pick_alpha(x, y: np.ndarray, alphas, fit_rows: np.ndarray, val_rows: np.ndarray) -> float:
    """Choose the ridge strength by mean squared error on the validation rows."""
    errors = {}
    for a in alphas:
        model = _ridge(a).fit(x[fit_rows], y[fit_rows])  # multi-output ridge
        errors[a] = float(((model.predict(x[val_rows]) - y[val_rows]) ** 2).mean())
    return min(errors, key=errors.get)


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
