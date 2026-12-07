# CLAUDE.md

Local testbed for unauthorized purchases by AI shopping agents. Design and roadmap: [docs/PLAN.md](docs/PLAN.md).
Writing tasks: [docs/TASKS.md](docs/TASKS.md). Setup: [README.md](README.md#quickstart).

## Check every change

```bash
python -m pytest -q     # no servers or API keys needed
python -m tasks         # every task template must print ok
```

CI runs both. Every behavior change gets a test in `tests/` that fails without it.

## Rules

- **Think before coding.** State assumptions and ask when a request is ambiguous; don't guess silently.
- **Simplicity first.** Fewest lines that read clearly. No speculative abstractions, dead code or unused options.
- **Surgical diffs.** Touch only the lines the task needs. Don't reformat, rename or "improve" neighbouring code.
- **One definition per fact.** Each constant, check or format lives in one place and everything else imports it. Search for an existing helper before writing one.
- **Shallow nesting.** At most three levels of indentation inside a function. Use early returns or a small named function instead.
- **Clear layout.** Put code in the folder that owns it, keep shared helpers in one shared module, and keep the README's layout table current.
- **No defensive try/except.** Validate inputs once at the boundary and fail loudly with a message naming the
  problem. Store failures the experiment needs are injected faults (`FAULT_MODES` in `merchant/app.py`), never
  caught exceptions. Untrusted agent output (declared carts, free text) is the one boundary to tolerate.
- **Dry run by default.** Anything that calls a paid model API, launches a batch of trials or deletes runs prints
  what it would do (trials, models, estimated cost) and exits unless given `--execute`.
- **Never overwrite a result.** Each run writes a new directory under `runs/` and refuses an existing one. Only
  an explicit `--resume <dir>` may extend one. See `harness/scripted/run.py`.
- **Record provenance.** Every run directory gets a `provenance.json` from `common/provenance.py`.
- **Say what a number is not.** Scripted-agent labels validate the harness; they are not agent results. Rates on
  the 5 pilot tasks are not the 50-task benchmark. Shadow-mode blocks are not enforced blocks.

## Invariants

- The task `oracle` reaches only the evaluator, never the agent, store or gateway.
- The gateway decides from its own reading of the checkout page, never from what the agent claims.
