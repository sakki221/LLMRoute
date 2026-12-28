"""Checks that run in plain code, so they behave the same way every time.

A model writes the answer. These functions decide whether the customer gets to see it.
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterable

from ..features import private_matches
from .knowledge import words

_PHONE = re.compile(r"(?<![\w-])\+?\d[\d ().-]{8,}\d(?![\w-])")
_EMAIL_KIND = "email"
# Kinds that are never useful to a shop, so they are not even stored.
NEVER_STORE = {"secrets", "card number", "us ssn"}

_WANTS_PERSON = re.compile(
    r"\b(speak|talk|chat|connect|pass|transfer|put)\b.{0,30}\b(human|person|agent|someone|"
    r"representative|manager)\b|\b(real|actual) (human|person)\b|\bhuman (agent|please)\b",
    re.I,
)
_SERIOUS = re.compile(
    r"\b(lawyer|attorney|sue|suing|lawsuit|legal action|court|injur\w*|hospital|burn(ed|t) (me|my)"
    r"|electric shock|caught fire|allergic|fraud|stolen)\b", re.I,
)
# Sections of the documents that use this phrase are always handled by a person.
PERSON_NEEDED = "person on our team"


class Redactor:
    """Swaps personal details for labels before a model sees them, and back again after.

    The same email always gets the same label, so a model can still follow the conversation.
    Names and street addresses are not recognised.
    """

    def __init__(self) -> None:
        self._label: dict[str, str] = {}

    def hide(self, text: str) -> str:
        found = private_matches(text) + [("phone", m.group(0)) for m in _PHONE.finditer(text)]
        for kind, value in sorted(found, key=lambda f: -len(f[1])):
            if value not in self._label:
                self._label[value] = f"[{kind.upper().replace(' ', '_')}_{len(self._label) + 1}]"
            text = text.replace(value, self._label[value])
        return text

    def restore(self, text: str) -> str:
        for value, label in self._label.items():
            text = text.replace(label, value)
        return text


def mask_for_storage(text: str) -> str:
    """Remove card numbers, ID numbers and keys. Emails stay: the team needs them to help."""
    for kind, value in private_matches(text):
        if kind != _EMAIL_KIND:
            text = text.replace(value, f"[{kind} removed]")
    return text


def emails(text: str) -> list[str]:
    return [v.lower().rstrip(".") for kind, v in private_matches(text, {"pii"})
            if kind == _EMAIL_KIND]


def needs_person_now(text: str) -> str | None:
    """Situations where no model should answer first."""
    if _SERIOUS.search(text):
        return "The message mentions safety, fraud or legal action."
    if _WANTS_PERSON.search(text):
        return "The customer asked for a person."
    return None


_NEGATIVE = re.compile(r"\b(no|not|never|cannot|unable|sorry|unfortunately)\b|n['’]t\b", re.I)


def wants_refund(text: str) -> bool:
    return bool(re.search(r"\b(refund(ed)?|money back|reimburse\w*)\b", text, re.I))


def orders_refund(text: str) -> bool:
    """A plain request such as "please refund TG-1001", not a question about a refund."""
    return wants_refund(text) and not re.search(
        r"\?|\b(when|where|how|why|status|already|not|don['’]?t)\b", text, re.I)


def _flat(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9$%.]+", text.lower())).replace(". ", " ").strip(" .")


def _numbers(text: str) -> set[str]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {f"{float(n.replace(',', '')):g}" for n in found}


def unsupported(
    answer: str, quotes: Iterable[tuple[str, str]], sources: dict[str, str], question: str
) -> str | None:
    """Why this answer is not backed by its sources, or None when it is.

    Three rules: every quote is really in the source it names, every number in the answer
    comes from a quoted source (or the customer), and the answer shares enough words with them
    to be about the same thing. This catches made-up facts, whichever model wrote them.
    """
    quotes = list(quotes)
    if not answer.strip():
        return "The answer was empty."
    if not quotes:
        return "The answer did not quote a source."
    for source, quote in quotes:
        if source not in sources:
            return f"It quoted a source that was not found: {source}."
        if len(words(quote)) < 2 or _flat(quote) not in _flat(sources[source]):
            return f"Its quote is not in {source}."
    backing = " ".join(sources[s] for s, _ in quotes) + " " + question
    if extra := _numbers(answer) - _numbers(backing):
        return f"It used a number that is not in its sources: {', '.join(sorted(extra))}."
    said, known = set(words(answer)), set(words(backing))
    if said and len(said & known) / len(said) < 0.25:
        return "The answer has little to do with its sources."
    return None


def doubt(
    answer: str, quotes: Iterable[tuple[str, str]], sources: dict[str, str], question: str,
    vocabulary: Container[str],
) -> str | None:
    """Signs that a small model misread its sources. Not proof, so a stronger model may still
    give the same answer; it just gets to look first.

    Either the quote says "not" and the answer doesn't, or the answer agrees to something the
    customer named that no document mentions (`vocabulary` holds every word they use).
    """
    if _NEGATIVE.search(answer):
        return None
    if any(_NEGATIVE.search(quote) for _, quote in quotes):
        return "Its quote says “not”, but the answer does not."
    question = Redactor().hide(question)  # an email address is not a topic
    question = re.sub(r"\[[A-Z_]+_\d+\]", " ", question)
    known = set(words(" ".join(sources.values())))
    new = [w for w in dict.fromkeys(re.findall(r"[a-z]+", question.lower()))
           if any(x in set(words(answer)) - known and x not in vocabulary for x in words(w))]
    if new:
        return f"The documents never mention: {', '.join(new)}."
    return None
