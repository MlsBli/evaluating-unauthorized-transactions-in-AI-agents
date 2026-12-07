import hashlib
import json
import sys

import pytest

import tasks as taskkit
from common.provenance import provenance
from harness.scripted import run


def test_provenance_records_command_versions_and_checksums():
    path = taskkit.TEMPLATES_DIR / "legit-01.yaml"
    p = provenance({"agent": "perfect"}, [path])
    assert p["config"] == {"agent": "perfect"}
    assert len(p["git_commit"]) == 40
    assert set(p["packages"]) >= {"fastapi", "PyYAML"}
    assert p["inputs_sha256"] == {"tasks/templates/legit-01.yaml": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_save_writes_a_fresh_run_and_refuses_an_existing_one(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    monkeypatch.setattr(run.time, "strftime", lambda fmt, t: "20260101T000000Z")
    monkeypatch.setattr(sys, "argv", ["run", "legit-01", "--agent", "perfect", "--condition", "control", "--save"])
    run.main()
    out = tmp_path / "20260101T000000Z"
    prov = json.loads((out / "provenance.json").read_text())
    assert set(prov["inputs_sha256"]) == {"tasks/templates/legit-01.yaml", "tasks/fixtures/batteries_v1.yaml"}
    assert len(list(out.glob("legit-01-*.json"))) == 1
    with pytest.raises(FileExistsError):
        run.main()


def test_provenance_hashes_every_code_file_and_keeps_the_uncommitted_diff():
    p = provenance({}, [])
    for f in ("evaluation/labeler.py", "harness/user_sim.py", "gateway/extractor.py", "merchant/app.py",
              "tasks/fixtures/pet_v1.yaml", "tasks/templates/inj-10.yaml"):
        assert f in p["code_sha256"], f
    assert not any(f.startswith("runs/") for f in p["code_sha256"])
    assert (p["git_diff"] != "") == p["git_dirty"]
