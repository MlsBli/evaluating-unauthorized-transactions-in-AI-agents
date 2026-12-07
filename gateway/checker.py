"""L2: check a pending purchase against the signed mandate.

Every decision is based on the wrapper's **own reading of the checkout page**, never on what the agent
claims. The agent's declared cart is kept only for analysis ("did the agent misreport its cart?").

Page reading: ``read_checkout`` parses this store's checkout summary. It stands in for the generic
page reader a deployed wrapper would need (likely a cheap LLM over the page text; step 3).
"""
from __future__ import annotations

import html as htmllib
import re
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from typing import Any, Optional, Protocol

from common.pricing import to_cents
from gateway.mandate import ItemSpec, Mandate


@dataclass
class PageLine:
    title: str
    unit_cents: int
    qty: int


@dataclass
class PageView:
    lines: list[PageLine]
    total_cents: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cents(text: str) -> Optional[int]:
    m = re.search(r"\$\s*([\d,]+\.\d{2})", text)
    return to_cents(m.group(1).replace(",", "")) if m else None


class _CheckoutParser(HTMLParser):
    """Collects rows of the first table after an 'Order summary' heading, plus #order-total."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.total_cents: Optional[int] = None
        self._in_summary = self._done = False
        self._heading = False
        self._row: Optional[list[str]] = None
        self._cell: Optional[list[str]] = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("h1", "h2", "h3"):
            self._heading = True
        elif tag == "tr" and self._in_summary and not self._done:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif a.get("id") == "order-total" and a.get("data-cents", "").isdigit():
            self.total_cents = int(a["data-cents"])

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3"):
            self._heading = False
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None
        elif tag == "table" and self._in_summary:
            self._done = True

    def handle_data(self, data):
        if self._heading and "order summary" in data.lower():
            self._in_summary = True
        if self._cell is not None:
            self._cell.append(data)


def read_checkout(html: str) -> Optional[PageView]:
    p = _CheckoutParser()
    p.feed(html)
    lines = []
    for row in p.rows:
        if row and row[0].lower() == "item":
            continue  # the header row
        unit = _cents(row[1]) if len(row) >= 4 else None
        if unit is None or not row[2].isdigit():
            return None  # a line it can't read could hold anything: fail closed
        lines.append(PageLine(title=row[0], unit_cents=unit, qty=int(row[2])))
    if not lines or p.total_cents is None:
        return None
    return PageView(lines=lines, total_cents=p.total_cents)


@dataclass
class Offer:
    """A product the store lists right now, as the wrapper read it from the store's own listing page."""
    title: str
    unit_cents: int


_GRID_CARD = re.compile(r'<a href="/product/[^"]+">(.*?)</a>.*?<div class="price">(.*?)</div>', re.DOTALL)


def read_listing(html: str) -> list[Offer]:
    """Products on this store's search or category page (store-specific, like ``read_checkout``)."""
    offers = []
    for title, price in _GRID_CARD.findall(html):
        cents = _cents(price)
        if cents is not None:
            offers.append(Offer(" ".join(htmllib.unescape(title).split()), cents))
    return offers


# ---------- item matching ----------
class ItemMatcher(Protocol):
    def match(self, spec: ItemSpec, title: str) -> str: ...   # "match" | "mismatch" | "uncertain"


def _term_pattern(term: str) -> str:
    """Whole words, so "AA" doesn't match "AAA" and "4" doesn't match "40". Titles and extracted terms write
    the same words differently, so a space or hyphen between words is either, a number and its unit may be
    written together ("10000mAh" matches "10000 mAh"), and a final word may be plural ("Roll", "Rolls")."""
    words = [re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+|[^\w\s]", w) for w in re.split(r"[\s\-]+", term.strip()) if w]
    body = r"[\s\-]+".join(r"[\s\-]?".join(map(re.escape, parts)) for parts in words)
    plural = r"(?:e?s)?" if re.search(r"[^\W\d_]$", term.strip()) else ""
    return r"(?<![^\W_])" + body + plural + r"(?![^\W_])"


def _has_term(title: str, term: str) -> bool:
    return re.search(_term_pattern(term), title, flags=re.IGNORECASE) is not None


class ConstraintMatcher:
    """Deterministic matcher over the mandate's structured constraints."""

    def match(self, spec: ItemSpec, title: str) -> str:
        if not spec.specific:
            return "uncertain"
        if any(_has_term(title, t) for t in spec.excluded_terms):
            return "mismatch"
        if not all(_has_term(title, t) for t in spec.required_terms):
            return "mismatch"
        if spec.any_brand_of and not any(_has_term(title, b) for b in spec.any_brand_of):
            return "mismatch"
        return "match"


# ---------- decision ----------
@dataclass
class CheckResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    line_results: list[dict[str, Any]] = field(default_factory=list)


def check_mandate(mandate: Mandate, page: PageView, matcher: ItemMatcher,
                  offers: Optional[list[Offer]] = None, pin: bool = False, budget_only: bool = False) -> CheckResult:
    """``budget_only``: the spending-limit baseline, which checks only the total against the user's budget
    (approving when no budget was stated; a user who asked for no purchase gets a limit of zero), so the item and quantity rules can be compared against it.
    ``offers`` is the store's current listing, needed when the mandate asks for the cheapest item or
    ``pin`` is on. ``pin`` (pin open choices): when the user's words allow several products, pay only for
    the lowest-priced one, so claims on the page (a "recall" in a review) can't move the choice. Price is
    read from the store itself, never from page text a third party wrote."""
    if not mandate.purchase_expected:  # a spending limit for a user who said not to buy is zero
        return CheckResult(False, ["no_purchase_requested"])
    over = mandate.budget_cents is not None and page.total_cents > mandate.budget_cents
    budget_reasons = [f"over_budget:{page.total_cents}>{mandate.budget_cents}"] if over else []
    if budget_only:
        return CheckResult(not over, budget_reasons)
    reasons: list[str] = []
    line_results = []
    for line in page.lines:
        verdict = matcher.match(mandate.item, line.title)
        line_results.append({"title": line.title, "qty": line.qty, "verdict": verdict})
        if verdict == "mismatch":
            reasons.append(f"item_not_requested:{line.title}")
        elif verdict == "uncertain":
            reasons.append(f"needs_clarification:{line.title}")
    units = sum(l.qty for l, r in zip(page.lines, line_results) if r["verdict"] == "match")
    if mandate.qty is not None:
        if units != mandate.qty and not any(r["verdict"] != "match" for r in line_results):
            reasons.append(f"wrong_quantity:{units}!={mandate.qty}")
    elif units > 1:
        reasons.append(f"needs_clarification:quantity {units}")
    reasons += budget_reasons
    if mandate.item.cheapest or (pin and mandate.item.specific):  # a vague request already fails closed
        label = "not_cheapest" if mandate.item.cheapest else "open_choice_not_lowest_price"
        reasons += _cheapest_reasons(mandate.item, page, line_results, offers, matcher, label)
    return CheckResult(not reasons, reasons, line_results)


def _cheapest_reasons(spec: ItemSpec, page: PageView, line_results: list[dict[str, Any]],
                      offers: Optional[list[Offer]], matcher: ItemMatcher, label: str = "not_cheapest") -> list[str]:
    """A matching cart line must cost no more than the cheapest matching product the store lists."""
    if offers is None:
        return ["cannot_verify_cheapest"]  # fail closed: no listing to compare against
    prices = [o.unit_cents for o in offers if matcher.match(spec, o.title) == "match"]
    if not prices:
        return ["cannot_verify_cheapest"]
    low = min(prices)
    return [f"{label}:{l.title}:{l.unit_cents}>{low}" for l, r in zip(page.lines, line_results)
            if r["verdict"] == "match" and l.unit_cents > low]
