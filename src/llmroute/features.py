"""Request inspector: cheap features and a difficulty tier. No model calls."""

from __future__ import annotations

import re
from typing import Any

from .models import Features

_CODE = re.compile(
    r"```|\b(def|class|function|import|const|return|SELECT|INSERT|#include|public static)\b"
    r"|[{};]\s*$|=>|\bstack trace\b|\btraceback\b",
    re.I | re.M,
)
_REASONING = re.compile(
    r"\b(prove|proof|derive|step[- ]by[- ]step|trade-?offs?|analy[sz]e|compare and contrast|"
    r"design a|architecture|optimi[sz]e|why does|reason about|edge cases?|formal(ly)?)\b",
    re.I,
)
_MULTI = re.compile(
    r"\b(first|then|finally|also|additionally|and then)\b|^\s*(\d+[.)]|[-*])\s", re.I | re.M
)
_SIMPLE = re.compile(
    r"^\s*(what is|what's|who is|when did|define|translate|capital of|how do you say|"
    r"hi\b|hello\b|thanks)",
    re.I,
)

# Patterns for content that should stay on the machine.
_SECRETS = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "aws key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "api key": re.compile(r"\b(sk|pk|rk)-[A-Za-z0-9_\-]{20,}\b"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
}
_PII = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "card number": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "us ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def inspect_request(body: dict[str, Any], privacy_triggers: list[str] | None = None) -> Features:
    messages = body.get("messages") or []
    full = "\n".join(message_text(m.get("content")) for m in messages if isinstance(m, dict))
    last_user = ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            last_user = message_text(m.get("content"))
            break

    f = Features(text=full)
    f.tokens = max(1, len(full) // 4)  # rough: ~4 characters per token
    f.has_images = any(
        isinstance(m, dict)
        and isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
        for m in messages
    )
    f.has_tools = bool(body.get("tools"))
    f.has_code = bool(_CODE.search(full))
    f.reasoning_hits = len(_REASONING.findall(last_user))
    f.multi_step_hits = len(_MULTI.findall(last_user))
    f.simple_hits = 1 if _SIMPLE.search(last_user) and len(last_user) < 160 else 0

    triggers = set(privacy_triggers if privacy_triggers is not None else ["secrets", "pii"])
    if "secrets" in triggers:
        f.private_reasons += [k for k, rx in _SECRETS.items() if rx.search(full)]
    if "pii" in triggers:
        f.private_reasons += [k for k, rx in _PII.items() if rx.search(full)]
    f.private = bool(f.private_reasons)

    f.score, f.tier = score_difficulty(f, len(last_user))
    return f


def score_difficulty(f: Features, last_len: int) -> tuple[float, str]:
    """Combine features into a score, then a tier. Weights are first guesses."""
    s = 0.0
    s += min(f.tokens / 1000, 3.0)  # long context
    s += 1.0 if f.has_code else 0.0
    s += 0.75 * min(f.multi_step_hits, 4)
    s += 1.5 * min(f.reasoning_hits, 3)
    s += 0.5 if f.has_tools else 0.0
    s -= 1.5 * f.simple_hits
    if last_len > 1500:
        s += 1.0
    s = max(s, 0.0)
    if f.reasoning_hits >= 2:
        return s, "reasoning"
    if s >= 4.5:
        return s, "complex"
    if s >= 1.75:
        return s, "medium"
    return s, "simple"
