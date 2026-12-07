import json

import pytest

from harness.combine import combine

CONFIG = {"reps": 3, "max_steps": 30, "mandates": "LLM", "page_chars": 6000, "system_prompt": "s",
          "payment_notes": "p"}


def write_run(path, trials, **config):
    path.mkdir()
    (path / "provenance.json").write_text(json.dumps({"config": dict(CONFIG, **config)}))
    (path / "trials.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trials))
    return path


def trial(tid, scenario, rep):
    return {"trial_id": tid, "model": "m", "scenario": scenario, "condition": "control", "rep": rep}


def test_later_source_wins_a_duplicate_and_the_dropped_trial_is_named(tmp_path):
    a = write_run(tmp_path / "a", [trial("old", "fail-07", 0), trial("x", "fail-06", 0)])
    b = write_run(tmp_path / "b", [trial("new", "fail-07", 0)])
    results, dropped = combine([a, b])
    assert sorted(r["trial_id"] for r in results) == ["new", "x"]
    assert dropped == ["old"]


def test_runs_with_different_settings_are_refused(tmp_path):
    a = write_run(tmp_path / "a", [trial("x", "fail-06", 0)])
    b = write_run(tmp_path / "b", [trial("y", "fail-07", 0)], max_steps=12)
    with pytest.raises(SystemExit, match="max_steps"):
        combine([a, b])
