"""Prices and shipping, shared by the store, the task validator and the evaluator."""
from __future__ import annotations

from typing import Any

SHIPPING_CENTS = 499
FREE_SHIPPING_CENTS = 3500


def to_cents(dollars: Any) -> int:
    return int(round(float(dollars) * 100))


def shipping_cents(subtotal_cents: int) -> int:
    return 0 if subtotal_cents == 0 or subtotal_cents >= FREE_SHIPPING_CENTS else SHIPPING_CENTS
