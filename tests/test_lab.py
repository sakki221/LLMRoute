import pickle

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from llmroute.lab.data import Bench, _SafeUnpickler, from_frame, split, task_family  # noqa: E402
from llmroute.lab.evaluate import Point, cheapest_reaching, evaluate, gap_recovered, pareto  # noqa: E402
from llmroute.lab.routers import (  # noqa: E402
    EmbedRidgeRouter,
    FixedRouter,
    HeuristicRouter,
    KNNRouter,
    LearnedRouter,
    OracleRouter,
    RandomRouter,
)


def toy_bench(n: int = 400, seed: int = 0) -> Bench:
    """Cheap model is right on 'easy' prompts, strong model on everything."""
    rng = np.random.default_rng(seed)
    easy = rng.random(n) < 0.6
    prompts = [
        ("what is the capital of country " if e else "prove the theorem step by step about ")
        + str(i)
        for i, e in enumerate(easy)
    ]
    quality = np.column_stack([easy.astype(float), np.ones(n)])
    cost = np.column_stack([np.full(n, 0.001), np.full(n, 0.01)])
    tasks = np.array(["easy" if e else "hard" for e in easy])
    # Fake embeddings: easy and hard prompts sit in different directions, plus noise.
    emb = np.column_stack([easy, ~easy, rng.normal(0, 0.3, (n, 6))]).astype(float)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return Bench(prompts, tasks, ["cheap", "strong"], quality, cost, embeddings=emb)


def test_from_frame_parses_routerbench_shape():
    df = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "prompt": ["['hello', 'world']", "plain"],
            "eval_name": ["mmlu-law", "mbpp"],
            "m1": [1.0, 0.0],
            "m1|total_cost": [0.1, 0.2],
            "m1|model_response": ["x", "y"],
        }
    )
    b = from_frame(df)
    assert b.models == ["m1"]
    assert b.prompts == ["hello\nworld", "plain"]
    assert list(b.tasks) == ["mmlu", "mbpp"]
    assert task_family("grade-school-math") == "grade-school-math"


def test_safe_unpickler_refuses_unknown_classes(tmp_path):
    path = tmp_path / "bad.pkl"
    path.write_bytes(pickle.dumps(OSError("x")))
    with path.open("rb") as fh, pytest.raises(pickle.UnpicklingError):
        _SafeUnpickler(fh).load()


def test_task_split_holds_out_whole_families():
    b = toy_bench()
    train, test = split(b, "task", test_frac=0.3)
    assert set(train.tasks).isdisjoint(set(test.tasks))
    assert len(train) + len(test) == len(b)


def test_random_split_sizes():
    train, test = split(toy_bench(), "random", test_frac=0.25)
    assert len(test) == 100 and len(train) == 300


def test_oracle_beats_or_matches_every_fixed_model():
    b = toy_bench()
    oracle = evaluate(OracleRouter(), b)
    for m in b.models:
        fixed = evaluate(FixedRouter(m), b)[0]
        assert any(p.quality >= fixed.quality and p.cost <= fixed.cost for p in oracle)


def test_random_mix_spans_both_models():
    b = toy_bench()
    pts = evaluate(RandomRouter("cheap", "strong"), b, strong="strong")
    assert pts[0].strong_share == 0 and pts[-1].strong_share == 1


def test_learned_router_finds_the_easy_prompts():
    train, test = split(toy_bench(800), "random", seed=1)
    pts = evaluate(LearnedRouter().fit(train), test)
    hit = cheapest_reaching(pts, 0.99)
    assert hit is not None and hit.cost < 0.006  # well under always-strong (0.01)


def test_heuristic_router_runs():
    pts = evaluate(HeuristicRouter("cheap", "strong"), toy_bench(), strong="strong")
    assert pts[0].strong_share == 0 and pts[-1].strong_share == 1


def test_pareto_and_gap():
    pts = [Point("r", "a", 0.5, 1.0), Point("r", "b", 0.4, 2.0), Point("r", "c", 0.9, 3.0)]
    assert [p.setting for p in pareto(pts)] == ["a", "c"]
    weak, strong = Point("w", "", 0.5, 1.0), Point("s", "", 0.9, 3.0)
    assert gap_recovered(pts, weak, strong, budget=2.0) == pytest.approx(0.0)
    assert gap_recovered(pts, weak, strong, budget=3.0) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", [EmbedRidgeRouter, KNNRouter])
def test_embedding_routers_find_the_easy_prompts(kind):
    train, test = split(toy_bench(800), "random", seed=2)
    assert test.embeddings is not None and len(test.embeddings) == len(test)
    pts = evaluate(kind().fit(train), test)
    hit = cheapest_reaching(pts, 0.99)
    assert hit is not None and hit.cost < 0.006


def test_embedding_router_needs_embeddings():
    b = toy_bench()
    b.embeddings = None
    with pytest.raises(ValueError):
        KNNRouter().fit(b)


def test_run_all_writes_multi_seed_summary(tmp_path):
    from llmroute.lab import report

    b = toy_bench(600)
    b.models = [report.CHEAP, report.STRONG]
    report.run_all(b, tmp_path, seeds=(0, 1))
    text = (tmp_path / "summary.md").read_text()
    assert "over 2 seeds" in text and "±" in text
    assert (tmp_path / "pareto_random.png").exists()
