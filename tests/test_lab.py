import pickle

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from llmroute.lab.data import Bench, _SafeUnpickler, from_frame, split, task_family  # noqa: E402
from llmroute.lab.evaluate import (  # noqa: E402
    Point,
    cheapest_reaching,
    cost_for_quality,
    evaluate,
    gap_recovered,
    hull,
    pareto,
    quality_at_cost,
)
from llmroute.lab.routers import (  # noqa: E402
    EmbedRidgeRouter,
    FallbackRouter,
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
    # Halfway in cost between settings a and c, mixing them at random gives half the gap.
    assert gap_recovered(pts, weak, strong, budget=2.0) == pytest.approx(0.5)
    assert gap_recovered(pts, weak, strong, budget=3.0) == pytest.approx(1.0)
    assert gap_recovered(pts, weak, strong, budget=0.5) is None


def test_hull_drops_points_under_the_mixing_line():
    pts = [Point("r", "a", 0.2, 1.0), Point("r", "b", 0.3, 2.0), Point("r", "c", 0.8, 3.0)]
    assert [p.setting for p in hull(pts)] == ["a", "c"]
    assert quality_at_cost(pts, 2.0) == pytest.approx(0.5)
    assert cost_for_quality(pts, 0.5) == pytest.approx(2.0)
    assert cost_for_quality(pts, 0.9) is None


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


def test_fallback_router_sends_unfamiliar_prompts_to_best_single_model():
    b = toy_bench(800)
    train, test = split(b, "random", seed=3)
    router = FallbackRouter(KNNRouter).fit(train)
    assert router.name == "learned (embeddings + kNN + fallback)"
    # Familiar prompts: only a few should be flagged.
    assert router.unfamiliar(test).mean() < 0.2
    # Unfamiliar prompts: embeddings pointing somewhere new are all flagged, and at lam=0
    # they go to the best single model on training data (the strong one).
    odd = test.subset(np.arange(20))
    odd.embeddings = np.tile(np.eye(8)[7], (20, 1))
    assert router.unfamiliar(odd).all()
    setting, picks = router.choices(odd)[0]
    assert setting == "lam=0" and (picks == 1).all()
