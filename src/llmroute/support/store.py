"""Conversations and refunds in a local SQLite file, so they survive a restart."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY, created REAL NOT NULL, updated REAL NOT NULL,
  status TEXT NOT NULL,            -- agent | waiting (for a person) | closed
  reason TEXT,                     -- why a person is needed
  pending TEXT                     -- order id of a refund waiting for the customer's "yes"
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, conversation TEXT NOT NULL, ts REAL NOT NULL,
  role TEXT NOT NULL,              -- customer | agent | person
  text TEXT NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages (conversation, id);
CREATE TABLE IF NOT EXISTS refunds (
  order_id TEXT PRIMARY KEY,       -- the key itself stops a second refund for one order
  amount REAL NOT NULL, conversation TEXT NOT NULL, ts REAL NOT NULL
);
"""


class SupportStore:
    def __init__(self, path: str) -> None:
        if path != ":memory:":
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            path = str(p)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)

    def create(self) -> str:
        cid, now = uuid.uuid4().hex[:12], time.time()
        with self._db as db:
            db.execute("INSERT INTO conversations VALUES (?,?,?,?,NULL,NULL)",
                       (cid, now, now, "agent"))
        return cid

    def add(self, cid: str, role: str, text: str, **data: Any) -> None:
        now = time.time()
        with self._db as db:
            db.execute("INSERT INTO messages (conversation, ts, role, text, data) "
                       "VALUES (?,?,?,?,?)", (cid, now, role, text, json.dumps(data)))
            db.execute("UPDATE conversations SET updated=? WHERE id=?", (now, cid))

    def set_status(self, cid: str, status: str, reason: str | None = None) -> None:
        with self._db as db:
            db.execute("UPDATE conversations SET status=?, reason=? WHERE id=?",
                       (status, reason, cid))

    def set_pending(self, cid: str, order_id: str | None) -> None:
        with self._db as db:
            db.execute("UPDATE conversations SET pending=? WHERE id=?", (order_id, cid))

    def refund(self, order_id: str, amount: float, cid: str) -> bool:
        """Record a refund. False when this order was refunded before."""
        try:
            with self._db as db:
                db.execute("INSERT INTO refunds VALUES (?,?,?,?)",
                           (order_id, amount, cid, time.time()))
            return True
        except sqlite3.IntegrityError:
            return False

    def refunded(self, order_id: str) -> bool:
        q = "SELECT 1 FROM refunds WHERE order_id=?"
        return self._db.execute(q, (order_id,)).fetchone() is not None

    def get(self, cid: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT * FROM conversations WHERE id=?", (cid,)).fetchone()
        if row is None:
            return None
        rows = self._db.execute(
            "SELECT id, ts, role, text, data FROM messages WHERE conversation=? ORDER BY id",
            (cid,))
        return {**dict(row), "messages": [
            {**dict(m), "data": json.loads(m["data"])} for m in rows.fetchall()]}

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        """Waiting conversations first, oldest waiting at the top; then the most recent."""
        rows = self._db.execute(
            "SELECT c.*, (SELECT text FROM messages m WHERE m.conversation=c.id AND "
            "m.role='customer' ORDER BY m.id DESC LIMIT 1) AS preview FROM conversations c "
            "ORDER BY c.status='waiting' DESC, "
            "CASE WHEN c.status='waiting' THEN c.updated ELSE -c.updated END LIMIT ?", (limit,))
        return [dict(r) for r in rows.fetchall()]

    def stats(self) -> dict[str, Any]:
        counts = dict(self._db.execute(
            "SELECT status, COUNT(*) FROM conversations GROUP BY status").fetchall())
        handed = cost = answers = 0
        for (data,) in self._db.execute("SELECT data FROM messages WHERE role='agent'"):
            d = json.loads(data)
            handed += d.get("outcome") == "handoff"
            answers += d.get("outcome") != "handoff"
            cost += d.get("cost_usd", 0)
        return {"conversations": sum(counts.values()), "waiting": counts.get("waiting", 0),
                "agent_replies": answers, "handoffs": handed, "cost_usd": round(cost, 6)}

    def close(self) -> None:
        self._db.close()
