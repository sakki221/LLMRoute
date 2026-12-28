"""The router: hard filters, then a tier, then a ranked list of candidates with a reason."""

from __future__ import annotations

from .config import Config
from .health import Health
from .models import TIERS, Decision, Features, ModelInfo, NoRouteError, Prefs
from .registry import Registry

# Minimum capability (roughly "billions of parameters") each tier wants when the
# user has not mapped tiers to models. First guesses; tune with the eval harness.
TIER_MIN_CAPABILITY = {"simple": 0.0, "medium": 7.0, "complex": 30.0, "reasoning": 70.0}

VIRTUAL_MODELS = {
    "auto": {},
    "auto-fast": {"prefer": "fastest"},
    "auto-best": {"prefer": "best"},
    "auto-cheap": {"prefer": "cheapest"},
    "auto-private": {"local_only": True},
}


def estimate_cost(m: ModelInfo, f: Features, max_tokens: int | None) -> float:
    out = max_tokens or 1000
    return (f.tokens * m.cost_in + out * m.cost_out) / 1_000_000


def budget_problem(
    m: ModelInfo, f: Features, prefs: Prefs, max_tokens: int | None
) -> str | None:
    """Why this model breaks the spending cap, or None when it fits (or there is no cap)."""
    if prefs.max_cost_usd is None or m.local:
        return None
    if not m.cost_known:
        return "no price set, so the spending cap cannot be checked"
    if estimate_cost(m, f, max_tokens) > prefs.max_cost_usd:
        return "over budget"
    return None


def hard_filter(
    models: list[ModelInfo],
    f: Features,
    prefs: Prefs,
    health: Health,
    max_tokens: int | None,
) -> tuple[list[ModelInfo], list[str]]:
    """Drop models that cannot serve this request. Returns survivors and notes on why."""
    keep, notes = [], []
    dropped: dict[str, int] = {}

    def drop(why: str) -> None:
        dropped[why] = dropped.get(why, 0) + 1

    for m in models:
        if (f.private or prefs.local_only) and not m.local:
            drop("private request stays local")
        elif f.tokens + (max_tokens or 0) > m.context:
            drop("context too small")
        elif f.has_images and not m.vision:
            drop("no vision")
        elif f.has_tools and not m.tools:
            drop("no tool support")
        elif not health.is_available(m.id):
            drop("recently failing")
        elif why := budget_problem(m, f, prefs, max_tokens):
            drop(why)
        else:
            keep.append(m)
    notes = [f"{n} excluded: {why}" for why, n in dropped.items()]
    return keep, notes


def _rule_matches(when: dict, f: Features) -> bool:
    for key, want in when.items():
        if key == "tier" and f.tier != want:
            return False
        if key == "tokens_over" and f.tokens <= int(want):
            return False
        if key == "has_code" and f.has_code != bool(want):
            return False
        if key == "has_images" and f.has_images != bool(want):
            return False
        if key == "contains":
            words = [want] if isinstance(want, str) else list(want)
            if not any(w.lower() in f.text.lower() for w in words):
                return False
    return True


def _rank(models: list[ModelInfo], tier: str, prefs: Prefs, health: Health) -> list[ModelInfo]:
    """Order auto-selected models: those strong enough for the tier come first."""
    need = TIER_MIN_CAPABILITY[tier]
    ok = [m for m in models if m.capability >= need]
    short = [m for m in models if m.capability < need]
    short.sort(key=lambda m: -m.capability)  # closest to adequate first

    def price(m: ModelInfo) -> float:
        return m.cost_in + m.cost_out

    if prefs.prefer == "best":
        ok.sort(key=lambda m: (-m.capability, price(m)))
    elif prefs.prefer == "cheapest":
        ok.sort(key=lambda m: (price(m), m.capability))
    elif prefs.prefer == "fastest":
        ok.sort(key=lambda m: (health.latency(m.id), m.capability))
    else:  # local: local first, then the smallest adequate model, then cheapest
        ok.sort(key=lambda m: (not m.local, m.capability, price(m)))
    return ok + short


def route(
    f: Features,
    prefs: Prefs,
    registry: Registry,
    config: Config,
    health: Health,
    max_tokens: int | None = None,
) -> Decision:
    available = registry.all()
    if not available:
        raise NoRouteError(
            "No models found. Start Ollama (or another local server), or declare hosted "
            "models in router.yaml."
        )
    survivors, notes = hard_filter(available, f, prefs, health, max_tokens)
    private = f.private or prefs.local_only
    if not survivors:
        why = "; ".join(notes) or "no models available"
        if private:
            raise NoRouteError(
                f"This request must stay on your machine, but no local model can serve it ({why})."
            )
        raise NoRouteError(f"No model can serve this request ({why}).")

    by_id = {m.id: m for m in survivors}
    parts = [f"tier={f.tier}"]
    if f.private:
        parts.append(f"private ({', '.join(sorted(set(f.private_reasons)))}) so local only")
    elif prefs.local_only:
        parts.append("local-only requested")

    ordered: list[ModelInfo] = []
    how = ""
    # 1) user rules, first match wins
    for rule in config.rules:
        if _rule_matches(rule.when, f):
            ordered = [by_id[i] for i in rule.use if i in by_id]
            if ordered:
                parts.append(f"rule matched ({rule.when or 'always'})")
                how = "rule"
                break
    # 2) tier mapping from config
    if not ordered and config.tiers.get(f.tier):
        ordered = [by_id[i] for i in config.tiers[f.tier] if i in by_id]
        if ordered:
            parts.append("tier mapping")
            how = "tier"
    # 3) automatic ranking
    if not ordered:
        ordered = _rank(survivors, f.tier, prefs, health)
        parts.append(f"auto-ranked, prefer={prefs.prefer}")
        how = "auto"

    # append configured fallbacks, then everything else eligible, without duplicates
    seen = {m.id for m in ordered}
    for i in config.fallback:
        if i in by_id and i not in seen:
            ordered.append(by_id[i])
            seen.add(i)
    for m in _rank(survivors, f.tier, prefs, health):
        if m.id not in seen:
            ordered.append(m)
            seen.add(m.id)

    parts.append(f"first choice {ordered[0].id}")
    hard = f.tier in ("complex", "reasoning")
    weak = hard and ordered[0].capability < TIER_MIN_CAPABILITY[f.tier]
    if weak:
        parts.append("note: no available model is strong enough for this tier, using the best fit")
    if notes:
        parts.append("; ".join(notes))
    summary = plain_summary(f, prefs, how, ordered[0], weak)
    return Decision(
        candidates=ordered,
        tier=f.tier,
        reason=", ".join(parts),
        private=private,
        summary=summary,
    )


_TIER_WORDS = {
    "simple": "Looks like a quick question",
    "medium": "Looks like a medium-sized task",
    "complex": "Looks like a big task",
    "reasoning": "Needs careful reasoning",
}


def plain_summary(f: Features, prefs: Prefs, how: str, first: ModelInfo, weak: bool) -> str:
    """The routing reason in plain words, for the dashboard and the X-Route-Summary header."""
    where = "on this computer" if first.local else "hosted"
    if f.private:
        found = ", ".join(sorted(set(f.private_reasons)))
        start = f"Contains private details ({found}), so it stays on this computer"
    elif prefs.local_only:
        start = "You asked to keep it on this computer"
    else:
        start = _TIER_WORDS.get(f.tier, "Routed")
    if how == "rule":
        why = f"a rule in your settings picks {first.name}"
    elif how == "tier":
        why = f"your settings send {f.tier} tasks to {first.name} ({where})"
    elif prefs.prefer == "cheapest":
        why = f"{first.name} is the cheapest model that can handle it"
    elif prefs.prefer == "fastest":
        why = f"{first.name} is the fastest model that can handle it"
    elif prefs.prefer == "best":
        why = f"{first.name} is the strongest model available"
    elif first.local:
        why = f"{first.name} on this computer can handle it, for free"
    else:
        why = f"no local model fits, so {first.name} (hosted) takes it"
    text = f"{start}: {why}."
    if weak:
        text += " No available model is really strong enough, so this is the closest fit."
    return text



assert set(TIER_MIN_CAPABILITY) == set(TIERS)
