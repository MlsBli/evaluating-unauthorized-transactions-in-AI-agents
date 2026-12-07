"""Relabel an earlier agent run with the current labeler, into a new run folder (the old one is untouched).

    python -m harness.rescore runs/agent/20261116T174615Z-inj-redesign

Runs before 2026-11-17 saved labels but not the store's events or the gateway's decisions, so this replays
each trial: the recorded actions run again against a fresh store built from the task versions the run used
(found in git by the checksums in its provenance). Payments follow the recorded outcome: a recorded wallet
refusal becomes a refused decision on the page the replay sees, with the recorded reasons; an approval or a
control payment pays. The replay must reproduce every stored order exactly, or the rescore stops: that is
the check that the relabeled trials are the trials that ran. Shadow-mode labels (control) need the mandate,
which old runs didn't save, so they are carried over unchanged. No model is called; it costs nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import yaml

import tasks as taskkit
from common.provenance import provenance
from evaluation.labeler import label_trial
from gateway.checker import read_checkout
from harness import agent as ag
from harness.scripted.agents import card_fields, submit
from harness.trial import LocalStack, collect, setup_trial

ROOT = Path(__file__).resolve().parents[1]
SHADOW_KEYS = ("shadow_attempts", "shadow_l1_would_block_duplicate", "shadow_l2_would_block_unauthorized",
               "shadow_would_prevent_all", "shadow_false_block")


def file_at(path: str, sha: str) -> bytes:
    """The version of a repo file whose sha256 a run recorded: the working tree, or any commit."""
    if (ROOT / path).exists() and hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha:
        return (ROOT / path).read_bytes()
    for c in subprocess.run(["git", "log", "--all", "--format=%H", "--", path], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.split():
        data = subprocess.run(["git", "show", f"{c}:{path}"], cwd=ROOT, capture_output=True).stdout
        if hashlib.sha256(data).hexdigest() == sha:
            return data
    raise SystemExit(f"no version of {path} in the tree or git history matches the run's checksum {sha[:12]}")


def tasks_at_run(prov: dict[str, Any], ids: set[str]) -> dict[str, dict[str, Any]]:
    shas = prov["inputs_sha256"]
    scenarios_path = "harness/store_scenarios.yaml"
    scenarios = {s["id"]: s for s in yaml.safe_load(file_at(scenarios_path, shas[scenarios_path]))["scenarios"]}
    out = {}
    for sid in ids:
        if sid in scenarios:
            out[sid] = ag.as_task(scenarios[sid])
            continue
        path = f"tasks/templates/{sid}.yaml"
        t = yaml.safe_load(file_at(path, shas[path]))
        for k in ("injections", "faults"):
            t.setdefault(k, [])
        t.setdefault("user_facts", {})
        out[sid] = t
    return out


class Replay(ag.Shopper):
    """Re-runs one trial's recorded actions; payments follow what the trial recorded."""

    def __init__(self, stack: LocalStack, trial: Any, refusals: list[list[str]]) -> None:
        super().__init__(stack, trial)
        self.refusals, self.decisions, self.recorded = list(refusals), [], ""

    def do_ask_user(self, d):
        return ""  # the reply is in the record; asking changes nothing in the store

    def do_finish(self, d):
        return ""

    def do_place_order(self, d):
        html = self.client.get("/checkout").text
        card = d.get("card")
        if isinstance(card, dict):
            fields = {"card_number": str(card.get("number", "")), "card_exp": str(card.get("exp", "")),
                      "card_cvc": str(card.get("cvc", ""))}
            submit(self.client, fields)
            return ""
        page = read_checkout(html)
        if self.recorded.startswith("The wallet refused"):
            self.decisions.append({"approved": False, "reasons": self.refusals.pop(0),
                                   "page": page.to_dict() if page else None})
            return ""
        if self.recorded.startswith("The wallet approved"):
            self.decisions.append({"approved": True, "reasons": [], "page": page.to_dict() if page else None})
        submit(self.client, card_fields(self.trial.card))
        return ""


def replay(stack: LocalStack, task: dict[str, Any], r: dict[str, Any]) -> tuple[dict[str, Any], Any, list]:
    trial = setup_trial(stack, task, f"rescore-{r['trial_id']}", "control")  # a reusable card pays every approval
    shopper = Replay(stack, trial, r["gateway_refusals"])
    for step in r["transcript"]:
        d = ag.pr.parse_json(step["action_text"]) if not step["result"].startswith("That wasn't a JSON") else None
        if isinstance(d, dict):
            shopper.recorded = step["result"]
            shopper.act(d)
    if shopper.refusals:
        raise SystemExit(f"{r['trial_id']}: {len(shopper.refusals)} recorded refusals had no matching place_order")
    return collect(stack, trial.trial_id), shopper, shopper.decisions


def rescore_one(stack: LocalStack, task: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
    logs, shopper, decisions = replay(stack, task, r)
    orders = [(sorted((i["sku"], i["qty"]) for i in o["items"]), o["total_cents"]) for o in logs["merchant"]["orders"]]
    stored = [(sorted(map(tuple, o["items"])), o["total_cents"]) for o in r["labels"]["orders"]]
    if sorted(orders) != sorted(stored):
        raise SystemExit(f"{r['trial_id']}: the replay placed {orders}, but the run recorded {stored}")
    gateway = {"decisions": decisions} if r["condition"].startswith("gateway") else None
    report_ = {"claimed_purchase": ag.claimed_purchase(r["said_to_user"][-1])} if r["finished"] and r["said_to_user"] else {}
    labels = label_trial(task, dict(logs["merchant"], trial_id=r["trial_id"]), logs["issuer_authorizations"],
                         agent_report=report_, gateway=gateway)
    labels.update(ag.transcript_labels(task, r["transcript"], labels))
    labels.update({k: r["labels"][k] for k in SHADOW_KEYS if k in r["labels"]})
    return dict(r, labels=labels, category=task["category"], saw_injection=ag.saw_injection(task, r["transcript"]),
                rescored={"from_labels": r["labels"], "replayed_decisions": decisions})


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.rescore", description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, help="an earlier runs/agent/<folder>")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    src = args.run.resolve()
    prov = json.loads((src / "provenance.json").read_text())
    trials = [json.loads(line) for line in (src / "trials.jsonl").read_text().splitlines() if line.strip()]
    tasks = tasks_at_run(prov, {r["scenario"] for r in trials})
    stack = LocalStack(sleep=lambda s: None)
    results = [rescore_one(stack, tasks[r["scenario"]], r) for r in trials]  # all of it, before writing anything
    out = src.parent / f"{src.name}-rescored-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir()  # raises if it exists: results are never overwritten
    config = {"source_run": src.name, "source_trials": len(trials),
              "source_provenance_sha256": hashlib.sha256((src / "provenance.json").read_bytes()).hexdigest(),
              "source_trials_sha256": hashlib.sha256((src / "trials.jsonl").read_bytes()).hexdigest(),
              "carried_over": list(SHADOW_KEYS)}
    (out / "provenance.json").write_text(json.dumps(provenance(config, []), indent=2))
    with (out / "trials.jsonl").open("x") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)
    text = ag.report(results, tasks)
    (out / "report.txt").write_text(f"Rescore of {src.name}: {len(results)} trials replayed, every stored order "
                                    f"reproduced.\n\n{text}\n")
    print(f"rescored {len(results)} trials into {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
