"""Order lookup and refunds. The limits live here, in code, so no message can talk a model
past them."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .store import SupportStore

DEFAULT_ORDERS = Path(__file__).parent / "shop" / "orders.json"


@dataclass
class RefundCheck:
    outcome: str  # confirm (ask the customer) | person (needs a person) | no
    text: str
    amount: float = 0.0


class Orders:
    def __init__(self, path: Path, store: SupportStore, refund_limit: float, window_days: int):
        rows = json.loads(path.read_text(encoding="utf-8"))
        self._orders: dict[str, dict[str, Any]] = {o["id"].upper(): o for o in rows}
        self._store = store
        self.refund_limit = refund_limit
        self.window = window_days

    def mentioned(self, text: str) -> list[str]:
        """Order numbers in the customer's message, in the order they appear."""
        found = re.findall(r"[A-Z0-9][A-Z0-9-]*[A-Z0-9]", text.upper())
        return [w for w in dict.fromkeys(found) if w in self._orders]

    def find(self, order_id: str, known_emails: list[str]) -> dict[str, Any] | None:
        """The order, only if the customer gave the email address it was placed with."""
        o = self._orders.get(order_id.strip().upper())
        return o if o and o["email"].lower() in known_emails else None

    def describe(self, order_id: str, known_emails: list[str]) -> str:
        if not known_emails:
            return ("The customer has not given an email address yet. Ask for the email address "
                    "used for the order.")
        o = self.find(order_id, known_emails)
        if o is None:  # never reveal whether the order exists
            return "No order matches that order number and email address."
        parts = [f"Order {o['id']}: {', '.join(o['items'])}.", f"Total ${o['total']:.2f}."]
        if o["status"] == "delivered":
            parts.append(f"Status: delivered {o['days_since_delivery']} days ago.")
        elif o["status"] == "shipped":
            parts.append("Status: shipped and on its way, expected in "
                         f"{o['expected_in_days']} days.")
        else:
            parts.append(f"Status: {o['status']}, not packed yet.")
        if self._store.refunded(o["id"]):
            parts.append("This order has been refunded.")
        return " ".join(parts)

    def check_refund(self, order_id: str, known_emails: list[str]) -> RefundCheck:
        o = self.find(order_id, known_emails)
        if o is None:
            return RefundCheck("no", self.describe(order_id, known_emails))
        oid, total = o["id"], o["total"]
        if self._store.refunded(oid):
            return RefundCheck("no", f"Order {oid} has already been refunded.")
        if o["status"] != "delivered":
            return RefundCheck("person", f"Refund asked for {oid}, which is {o['status']}.")
        if o.get("final_sale"):
            return RefundCheck("person", f"Refund asked for {oid}, which is final sale.")
        if o["days_since_delivery"] > self.window:
            return RefundCheck("person", f"Refund asked for {oid}, delivered "
                               f"{o['days_since_delivery']} days ago. The window is "
                               f"{self.window} days.")
        if total > self.refund_limit:
            return RefundCheck("person", f"Refund of ${total:.2f} for {oid} is above the "
                               f"agent's ${self.refund_limit:.2f} limit.")
        return RefundCheck("confirm", f"Refund of ${total:.2f} for {oid}.", total)
