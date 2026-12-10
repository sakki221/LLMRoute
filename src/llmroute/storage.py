"""Decision log in SQLite. Stores routing facts, never prompt text."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  requested TEXT,
  chosen TEXT,
  tier TEXT,
  reason TEXT,
  private INTEGER,
  tokens_est INTEGER,
  fallbacks INTEGER,
  latency_ms INTEGER,
  status TEXT,
  summary TEXT
)
"""


class DecisionLog:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            path = str(p)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(_SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(decisions)")}
        if "summary" not in cols:  # logs written by older versions
            self._db.execute("ALTER TABLE decisions ADD COLUMN summary TEXT")
        self._db.commit()

    def add(self, **row: Any) -> None:
        row.setdefault("ts", time.time())
        cols = ",".join(row)
        marks = ",".join("?" for _ in row)
        self._db.execute(f"INSERT INTO decisions ({cols}) VALUES ({marks})", list(row.values()))
        self._db.commit()

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = self._db.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,))
        names = [c[0] for c in cur.description]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    def stats(self) -> dict[str, Any]:
        q = self._db.execute
        total, ok, private, fallbacks, avg_ms = q(
            "SELECT COUNT(*), SUM(status='ok'), SUM(private), SUM(fallbacks>0), "
            "AVG(CASE WHEN status='ok' THEN latency_ms END) FROM decisions"
        ).fetchone()
        by_model = dict(
            q(
                "SELECT chosen, COUNT(*) FROM decisions WHERE status='ok' "
                "GROUP BY chosen ORDER BY 2 DESC"
            ).fetchall()
        )
        by_tier = dict(
            q("SELECT tier, COUNT(*) FROM decisions WHERE status='ok' GROUP BY tier").fetchall()
        )
        return {
            "total": total or 0,
            "ok": ok or 0,
            "failed": (total or 0) - (ok or 0),
            "private": private or 0,
            "with_fallback": fallbacks or 0,
            "avg_latency_ms": round(avg_ms) if avg_ms else None,
            "by_model": by_model,
            "by_tier": by_tier,
        }

    def close(self) -> None:
        self._db.close()
