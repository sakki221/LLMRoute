"""The shop's documents: split into sections and searched by keyword (BM25).

BM25 ranks a section higher when it contains the question's rarer words. It needs no model,
no index server and no extra packages, and you can see exactly why a section was found.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Container
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCS = Path(__file__).parent / "shop" / "docs"

_STOP = set(
    "a an and are as at be but by can could do does for from had has have how i if in is it its "
    "me my of on or our please so that the their them then there they this to us was we what "
    "when where which who will with would you your some something any much "
    "many long should must may might need want".split()
)


@dataclass(frozen=True)
class Section:
    id: str  # "returns#return-window": the file, then the heading
    title: str  # "Returns and refunds: Return window"
    text: str


def words(text: str) -> list[str]:
    """Lower-case words without filler, cut to a rough stem so 'returned' finds 'return'."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("’", "")):
        if w in _STOP:
            continue
        for end in ("ing", "ed", "es", "s"):
            if w.endswith(end) and len(w) - len(end) >= 3:
                w = w[: -len(end)]
                break
        out.append(w[:-1] if w.endswith("e") and len(w) > 3 else w)
    return out


def load_sections(folder: Path) -> list[Section]:
    """Every `## heading` in every Markdown file becomes one section."""
    out: list[Section] = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        head, *parts = re.split(r"^##\s+", text, flags=re.M)
        name = re.search(r"^#\s+(.+)$", head, re.M)
        page = name.group(1).strip() if name else path.stem
        if not parts:  # a file without sections is one section
            parts = [f"{page}\n{re.sub(r'^#.*$', '', head, flags=re.M)}"]
        for part in parts:
            title, _, body = part.partition("\n")
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            if body.strip():
                out.append(Section(f"{path.stem}#{slug}", f"{page}: {title.strip()}",
                                   body.strip()))
    if not out:
        raise ValueError(f"No Markdown documents with text found in {folder}")
    return out


class Knowledge:
    K1, B = 1.4, 0.6  # usual BM25 settings: word repetition, and section length

    def __init__(self, sections: list[Section]) -> None:
        self.sections = sections
        # the heading counts double: it says what the section is about
        self._counts = [Counter(words(f"{s.title} {s.title} {s.text}")) for s in sections]
        self._sizes = [sum(c.values()) for c in self._counts]
        self._mean = sum(self._sizes) / len(sections)
        self._df = Counter(w for c in self._counts for w in c)

    @property
    def vocabulary(self) -> Container[str]:
        """Every word the documents use, as `words` writes it."""
        return self._df

    def search(self, query: str, k: int = 4) -> list[Section]:
        n = len(self.sections)
        scored = []
        for section, counts, size in zip(self.sections, self._counts, self._sizes, strict=True):
            score = 0.0
            for w in set(words(query)):
                if tf := counts.get(w, 0):
                    rarity = math.log(1 + (n - self._df[w] + 0.5) / (self._df[w] + 0.5))
                    norm = tf + self.K1 * (1 - self.B + self.B * size / self._mean)
                    score += rarity * tf * (self.K1 + 1) / norm
            if score > 0:
                scored.append((score, section))
        scored.sort(key=lambda pair: -pair[0])
        return [s for _, s in scored[:k]]
