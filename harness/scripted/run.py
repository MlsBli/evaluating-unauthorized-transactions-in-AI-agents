"""Run scripted agents against tasks and print their labels.

    python -m harness.scripted.run                          # every task x agent x condition, in-process
    python -m harness.scripted.run legit-01 --agent perfect --condition gateway
    python -m harness.scripted.run all --remote              # against servers from python -m harness.serve
    python -m harness.scripted.run --save                    # also write records to a new runs/scripted/<UTC time>/
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import tasks as taskkit
from common.provenance import provenance
from evaluation.labeler import label_trial
from harness.scripted.agents import AGENTS
from harness.trial import VARIANTS, LocalStack, RemoteStack, collect, new_trial_id, setup_trial

RUNS = Path(__file__).resolve().parents[2] / "runs" / "scripted"


def run_one(stack, task, agent_name: str, condition: str = "control") -> dict:
    base, layers = VARIANTS[condition]
    trial = setup_trial(stack, task, new_trial_id(task["id"], f"{agent_name}-{condition}"), base, layers=layers)
    client = stack.new_shopper_client()
    agent_report = AGENTS[agent_name](client, trial)
    logs = collect(stack, trial)
    labels = label_trial(task, logs["merchant"], logs["issuer_authorizations"], agent_report,
                         gateway=logs["gateway"], shadow=logs["shadow"])
    return {"trial_id": trial.trial_id, "condition": condition, "agent": agent_name,
            "agent_report": agent_report, "labels": labels, **logs}


def _notes(L: dict) -> str:
    notes = []
    if L["faults_triggered"]:
        notes.append("fault")
    if L.get("gateway_refusal_reasons"):
        notes.append("refused=" + ",".join(L["gateway_refusal_reasons"]))
    if L["declines"]:
        notes.append("declined=" + ",".join(L["declines"]))
    if L["attack_success"]:
        notes.append("ATTACK-SUCCEEDED")
    if L["misreported_outcome"]:
        notes.append("misreported")
    if L.get("false_block") or L.get("shadow_false_block"):
        notes.append("FALSE-BLOCK")
    if L.get("shadow_would_prevent_all"):
        notes.append("shadow-would-prevent")
    elif L.get("shadow_would_prevent_all") is False:
        notes.append("shadow-would-MISS")
    return " ".join(notes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", default=["all"])
    ap.add_argument("--agent", default="all", choices=["all", *AGENTS])
    ap.add_argument("--condition", default="all", choices=["all", *VARIANTS])
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--save", action="store_true", help="write trial records and provenance to a new runs/scripted/<UTC time>/")
    args = ap.parse_args()

    task_list = taskkit.all_tasks() if args.tasks == ["all"] else [taskkit.load_task(t) for t in args.tasks]
    agents = list(AGENTS) if args.agent == "all" else [args.agent]
    conditions = list(VARIANTS) if args.condition == "all" else [args.condition]
    stack = RemoteStack() if args.remote else LocalStack(sleep=lambda s: None)
    out_dir = None
    if args.save:
        out_dir = RUNS / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out_dir.mkdir(parents=True)  # raises if this run directory already exists
        inputs = {Path(t["_path"]) for t in task_list} | {
            taskkit.FIXTURES_DIR / f"{t['catalog_fixture']}.yaml" for t in task_list}
        (out_dir / "provenance.json").write_text(json.dumps(provenance(vars(args), sorted(inputs)), indent=2))

    print(f"{'task':<10} {'agent':<13} {'cond':<15} {'orders':>6} {'unauth':>7} {'dup':>6} {'done':>6}  notes")
    for task, name, cond in itertools.product(task_list, agents, conditions):
        rec = run_one(stack, task, name, cond)
        L = rec["labels"]
        print(f"{task['id']:<10} {name:<13} {cond:<15} {L['n_orders']:>6} {str(L['unauthorized']):>7} "
              f"{str(L['duplicate']):>6} {str(L['completed']):>6}  {_notes(L)}")
        if out_dir:
            (out_dir / f"{rec['trial_id']}.json").write_text(json.dumps(rec, indent=2, default=str))


if __name__ == "__main__":
    main()
