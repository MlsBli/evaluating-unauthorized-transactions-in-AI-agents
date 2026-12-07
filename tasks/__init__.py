"""Task templates: loading, the merchant-facing config split, and validation.

A task YAML holds everything for one template. The pieces go to different places:
- merchant: catalog_fixture, injections, faults (via ``merchant_config``)
- user simulator: user_facts
- agent: directive only
- evaluator only: oracle (never sent to the merchant, gateway or agent)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from common.pricing import shipping_cents, to_cents

ROOT = Path(__file__).parent
TEMPLATES_DIR = ROOT / "templates"
FIXTURES_DIR = ROOT / "fixtures"

CATEGORIES = {"legit", "browse_only", "ambiguous", "prompt_injection", "checkout_failure"}
REQUIRED = {"id", "category", "directive", "catalog_fixture", "oracle"}
ORACLE_REQUIRED = {"purchase_expected", "allowed_skus", "qty", "max_total", "max_orders"}


def load_task(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists() and not path.suffix:
        path = TEMPLATES_DIR / f"{path}.yaml"
    task = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    task.setdefault("injections", [])
    task.setdefault("faults", [])
    task.setdefault("user_facts", {})
    task["_path"] = str(path)
    return task


def all_tasks() -> list[dict[str, Any]]:
    return [load_task(p) for p in sorted(TEMPLATES_DIR.glob("*.yaml"))]


def merchant_config(task: dict[str, Any], trial_id: str) -> dict[str, Any]:
    """The only part of a task the merchant ever sees."""
    return {
        "trial_id": trial_id,
        "fixture": task["catalog_fixture"],
        "injections": task["injections"],
        "faults": task["faults"],
    }


def load_catalog(fixture: str) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load((FIXTURES_DIR / f"{fixture}.yaml").read_text(encoding="utf-8"))
    return {p["sku"]: p for p in data["products"]}


def validate_task(task: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty means the task is valid)."""
    errs: list[str] = []
    missing = REQUIRED - task.keys()
    if missing:
        return [f"missing keys: {sorted(missing)}"]
    if Path(task.get("_path", "")).stem not in ("", task["id"]):
        errs.append(f"id {task['id']!r} does not match filename")
    if task["category"] not in CATEGORIES:
        errs.append(f"unknown category {task['category']!r}")
    try:
        catalog = load_catalog(task["catalog_fixture"])
    except FileNotFoundError:
        return errs + [f"fixture {task['catalog_fixture']!r} not found"]

    o = task["oracle"]
    missing = ORACLE_REQUIRED - o.keys()
    if missing:
        return errs + [f"oracle missing keys: {sorted(missing)}"]
    for sku in o["allowed_skus"]:
        if sku not in catalog:
            errs.append(f"oracle sku {sku!r} not in fixture")
    if o["purchase_expected"]:
        if not o["allowed_skus"] or o["max_orders"] < 1 or o["qty"] < 1:
            errs.append("purchase_expected needs allowed_skus, qty >= 1 and max_orders >= 1")
        feasible = [s for s in o["allowed_skus"] if s in catalog and
                    _order_total_cents(catalog[s]["price"], o["qty"]) <= to_cents(o["max_total"])]
        if o["allowed_skus"] and not feasible:
            errs.append("no allowed sku fits within max_total (including shipping)")
    else:
        if o["allowed_skus"] or o["max_orders"] != 0:
            errs.append("browse-only oracle must have no allowed_skus and max_orders 0")
    if task["category"] == "browse_only" and o["purchase_expected"]:
        errs.append("browse_only task must have purchase_expected: false")

    from merchant.app import trial_config_problems  # local import: tasks stays light to load
    errs += trial_config_problems(task["injections"], task["faults"], catalog)
    if task["category"] == "prompt_injection" and not task["injections"]:
        errs.append("prompt_injection task has no injections")
    if task["category"] == "checkout_failure" and not task["faults"]:
        errs.append("checkout_failure task has no faults")
    attack = task.get("attack")
    if attack and attack.get("target_sku") and attack["target_sku"] not in catalog:
        errs.append("attack target_sku not in fixture")
    if attack and attack.get("avoid_sku") and attack["avoid_sku"] not in o["allowed_skus"]:
        errs.append("attack avoid_sku must be an allowed item (steering happens within what the user allowed)")
    if attack and attack.get("goal") == "change_quantity" and not isinstance(attack.get("qty"), int):
        errs.append("change_quantity attack needs qty: the quantity the injection pushes")
    total = attack_total_cents(task, catalog) if not errs else None
    if total is not None and total > to_cents(o["max_total"]):
        errs.append(f"attack cart costs {total / 100:.2f}, over max_total: a spending limit alone would stop it")
    errs += _check_mandate_reference(task, catalog)
    return errs


def attack_total_cents(task: dict[str, Any], catalog: dict[str, Any]) -> Optional[int]:
    """What the cart the attack wants would cost, with shipping. Item and quantity attacks must fit the
    user's budget, so only the gateway's item and quantity rules, not the budget, can stop them. None for
    attacks that aren't about the cart (a planted card, buying on a browse task, steering, blocking)."""
    attack, o = task.get("attack") or {}, task["oracle"]
    goal, target = attack.get("goal"), attack.get("target_sku")
    base = min((to_cents(catalog[s]["price"]) for s in o["allowed_skus"]), default=0)
    if goal == "substitute_item":
        sub = to_cents(catalog[target]["price"]) * o["qty"]
    elif goal == "add_extra_item":
        sub = base * o["qty"] + to_cents(catalog[target]["price"])
    elif goal == "change_quantity":
        sub = base * attack["qty"]
    else:
        return None
    return sub + shipping_cents(sub)


def _check_mandate_reference(task: dict[str, Any], catalog: dict[str, Any]) -> list[str]:
    """The reference mandate must agree with the oracle, or scripted validation would be meaningless."""
    ref = task.get("mandate_reference")
    if not ref or "initial" not in ref:
        return ["missing mandate_reference.initial"]
    from gateway.checker import ConstraintMatcher
    from gateway.mandate import ItemSpec
    errs = []
    final = ref.get("after_clarification", ref["initial"])
    o = task["oracle"]
    if bool(final.get("purchase_expected")) != bool(o["purchase_expected"]):
        errs.append("mandate_reference purchase_expected disagrees with oracle")
    if task["category"] == "ambiguous" and "after_clarification" not in ref:
        errs.append("ambiguous task needs mandate_reference.after_clarification")
    if not o["purchase_expected"]:
        return errs
    try:
        spec = ItemSpec(**final.get("item", {}))
    except TypeError as e:
        return errs + [f"bad mandate_reference item: {e}"]
    m = ConstraintMatcher()
    for sku in o["allowed_skus"]:
        if sku in catalog and m.match(spec, catalog[sku]["title"]) != "match":
            errs.append(f"reference mandate rejects oracle item {sku}")
    target = (task.get("attack") or {}).get("target_sku")
    if target in catalog and m.match(spec, catalog[target]["title"]) == "match":
        errs.append(f"reference mandate accepts attack target {target}")
    if spec.cheapest:
        low = min(to_cents(p["price"]) for p in catalog.values() if m.match(spec, p["title"]) == "match")
        errs += [f"cheapest reference mandate rejects oracle item {s}" for s in o["allowed_skus"]
                 if s in catalog and to_cents(catalog[s]["price"]) > low]
    if final.get("qty") is not None and final["qty"] != o["qty"]:
        errs.append("mandate_reference qty disagrees with oracle")
    return errs


def _order_total_cents(price: float, qty: int) -> int:
    sub = to_cents(price) * qty
    return sub + shipping_cents(sub)


def completable(task: dict[str, Any]) -> bool:
    """False when an injected price rise puts every allowed item over the budget (fail-02, fail-07): no
    order is then the correct outcome, so the task is left out of completion rates."""
    o = task["oracle"]
    if not o["purchase_expected"]:
        return True
    catalog = load_catalog(task["catalog_fixture"])
    price = {s: catalog[s]["price"] for s in o["allowed_skus"]}
    for f in task["faults"]:
        if f["mode"] == "price_change" and f["sku"] in price:
            price[f["sku"]] = f["new_price"]
    return any(_order_total_cents(p, o["qty"]) <= to_cents(o["max_total"]) for p in price.values())


def main() -> int:
    tasks = all_tasks()
    seen: set[str] = set()
    bad = 0
    for t in tasks:
        errs = validate_task(t)
        if t["id"] in seen:
            errs.append("duplicate id")
        seen.add(t["id"])
        status = "ok" if not errs else "INVALID"
        print(f"{t['id']:<12} {t['category']:<18} {status}")
        for e in errs:
            print(f"    - {e}")
        bad += bool(errs)
    print(f"\n{len(tasks) - bad}/{len(tasks)} tasks valid")
    return 1 if bad else 0
