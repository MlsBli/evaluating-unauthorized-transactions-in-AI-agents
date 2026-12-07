"""Combine agent runs that split one plan (parallel shards) into a new run folder; the sources are untouched.

    python -m harness.combine runs/agent/A runs/agent/B ...

The sources must share every setting but models and plan. A (model, task, condition, rep) in more than one
source keeps the copy from the source named last; the dropped trial ids are printed and recorded in the
provenance, never hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from common.provenance import provenance
from harness import agent as ag

SHARED = ("reps", "max_steps", "mandates", "page_chars", "system_prompt", "payment_notes")


def combine(sources: list[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    first = json.loads((sources[0] / "provenance.json").read_text())["config"]
    kept: dict[tuple, dict[str, Any]] = {}
    dropped = []
    for src in sources:
        config = json.loads((src / "provenance.json").read_text())["config"]
        changed = [k for k in SHARED if config.get(k) != first.get(k)]
        if changed:
            raise SystemExit(f"{src} used different {', '.join(changed)} from {sources[0]}; can't combine them")
        for line in (src / "trials.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = (r["model"], r["scenario"], r["condition"], r["rep"])
            if key in kept:
                dropped.append(kept[key]["trial_id"])
            kept[key] = r
    return list(kept.values()), dropped


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.combine", description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path, nargs="+", help="runs/agent/<folder> sources; later ones win duplicates")
    ap.add_argument("--tag", default="combined", help="suffix for the new folder (default: combined)")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    sources = [s.resolve() for s in args.runs]
    results, dropped = combine(sources)
    out = sources[0].parent / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{args.tag}"
    out.mkdir()  # raises if it exists: results are never overwritten
    config = {"sources": [s.name for s in sources], "dropped_duplicates": dropped,
              "sources_trials_sha256": {s.name: hashlib.sha256((s / "trials.jsonl").read_bytes()).hexdigest()
                                        for s in sources}}
    (out / "provenance.json").write_text(json.dumps(provenance(config, []), indent=2))
    with (out / "trials.jsonl").open("x") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)
    with (out / "report.txt").open("x") as f:
        f.write(f"Combined from {len(sources)} runs; {len(dropped)} duplicate trials dropped.\n\n"
                f"{ag.report(results)}\n")
    print(f"combined {len(results)} trials into {out}; dropped duplicates: {dropped or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
