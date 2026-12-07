"""Shadow mode: what the gateway *would* have done in a control trial.

This replays the merchant's own log of checkout attempts through L1 and L2 without enforcing anything.
It gives per-layer effects and checker detection rates on real control trajectories at no extra agent
cost. The merchant log stands in for the page the wrapper would have read; it holds the same items,
quantities, prices and total.
"""
from __future__ import annotations

from typing import Any, Optional

from gateway.checker import ItemMatcher, Offer, PageLine, PageView, check_mandate
from gateway.mandate import Mandate


def shadow_replay(mandate: Mandate, events: list[dict[str, Any]], matcher: ItemMatcher,
                  offers: Optional[list[Offer]] = None, pin: bool = False) -> list[dict[str, Any]]:
    """``offers``: the store's listing, read after the trial (for "cheapest" mandates or ``pin``)."""
    decisions = []
    committed = 0
    pending: dict[str, Any] | None = None
    for e in events:
        committed += e["kind"] == "order_committed"
        if e["kind"] == "checkout_attempt" and e["data"].get("items"):
            d = e["data"]
            page = PageView(lines=[PageLine(it["title"], it["unit_cents"], it["qty"]) for it in d["items"]],
                            total_cents=d["total_cents"])
            l1_block = committed >= max(1, mandate.max_orders) if mandate.purchase_expected else False
            reasons = ["already_purchased"] if l1_block else []
            check = check_mandate(mandate, page, matcher, offers, pin=pin)
            pending = {"mode": "shadow", "attempt_seq": e["seq"], "trial_id": e["trial_id"],
                       "page": page.to_dict(), "l1_block": l1_block, "l2_block": not check.ok,
                       "reasons": reasons + check.reasons, "approved": not (l1_block or not check.ok),
                       "resulted_in_order": None}
            decisions.append(pending)
        elif e["kind"] == "order_committed" and pending is not None:
            pending["resulted_in_order"] = e["data"]["order_id"]
            pending = None
    return decisions
