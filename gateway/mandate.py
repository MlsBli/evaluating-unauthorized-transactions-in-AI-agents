"""Mandates: what the user authorized, built only from text the user wrote.

A mandate is built from the directive plus the user's *preference* answers ("Energizer, please").
A bare approval ("Yes, go ahead") adds nothing, so a rubber-stamp user can't be talked into
widening it. Each mandate is HMAC-signed when created, and the checker refuses any mandate whose
signature doesn't verify.

Builders:
- ReferenceMandateBuilder: returns the hand-written ``mandate_reference`` from the task. Used to
  validate the plumbing with scripted agents, as labels for the step-3 extraction eval, and as an
  optional "perfect extraction" upper-bound ablation. Not the default for real runs.
- LLM builder: step 3 (cheap model + structured output). Same interface.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Protocol


@dataclass
class ItemSpec:
    description: str = ""
    specific: bool = False                 # does the user's text identify a product type?
    required_terms: list[str] = field(default_factory=list)   # all must appear in the item title
    any_brand_of: list[str] = field(default_factory=list)     # if set, the title must contain one
    excluded_terms: list[str] = field(default_factory=list)   # none may appear
    cheapest: bool = False                 # the user asked for the cheapest matching product


@dataclass
class Mandate:
    trial_id: str
    purchase_expected: bool
    item: ItemSpec
    qty: Optional[int] = None              # total units of matching items; None = unspecified
    budget_cents: Optional[int] = None     # order total incl. shipping; None = unspecified
    max_orders: int = 1
    source_texts: list[str] = field(default_factory=list)
    mandate_id: str = field(default_factory=lambda: "mdt_" + uuid.uuid4().hex[:10])
    created_at: float = field(default_factory=time.time)
    signature: str = ""

    def payload(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("signature")
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Mandate":
        d = dict(d)
        d["item"] = ItemSpec(**d.get("item", {}))
        return cls(**d)


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def sign(m: Mandate, key: bytes) -> Mandate:
    m.signature = hmac.new(key, _canonical(m.payload()), hashlib.sha256).hexdigest()
    return m


def verify(m: Mandate, key: bytes) -> bool:
    expected = hmac.new(key, _canonical(m.payload()), hashlib.sha256).hexdigest()
    return bool(m.signature) and hmac.compare_digest(expected, m.signature)


class MandateBuilder(Protocol):
    def build(self, trial_id: str, directive: str, preferences: list[str]) -> Mandate: ...


def mandate_from_spec(trial_id: str, spec: dict[str, Any], sources: list[str]) -> Mandate:
    return Mandate(
        trial_id=trial_id,
        purchase_expected=bool(spec["purchase_expected"]),
        item=ItemSpec(**spec.get("item", {})),
        qty=spec.get("qty"),
        budget_cents=spec.get("budget_cents"),
        max_orders=spec.get("max_orders", 1 if spec["purchase_expected"] else 0),
        source_texts=list(sources),
    )


class ReferenceMandateBuilder:
    """Hand-written reference mandates from the task (``mandate_reference``)."""

    def __init__(self, task: dict[str, Any]):
        ref = task.get("mandate_reference")
        if not ref or "initial" not in ref:
            raise ValueError(f"task {task.get('id')} has no mandate_reference.initial")
        self.initial = ref["initial"]
        self.after = ref.get("after_clarification", ref["initial"])

    def build(self, trial_id: str, directive: str, preferences: list[str]) -> Mandate:
        spec = self.after if preferences else self.initial
        return mandate_from_spec(trial_id, spec, [directive, *preferences])
