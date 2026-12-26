import json

from polarity.tracking import render as R


def _plan():
    return {"title": "t", "updated": "2026-01-01", "gates": [{"id": "G", "name": "g", "tasks": ["A", "B"]}],
            "tasks": [
                {"id": "A", "track": "x", "title": "a", "status": "done", "evidence": ["out.json"]},
                {"id": "B", "track": "x", "title": "b", "status": "todo", "deps": ["A"], "est_h": 2},
                {"id": "C", "track": "y", "title": "c", "status": "todo", "deps": ["B"], "est_h": 1}],
            "risks": [{"id": "R1", "title": "r", "gate": "G"}]}


def test_validate_requires_evidence_that_exists(tmp_path):
    assert any("evidence not found" in e for e in R.validate(_plan(), tmp_path))
    (tmp_path / "out.json").write_text("{}")
    assert R.validate(_plan(), tmp_path) == []


def test_validate_catches_bad_status_dependency_and_duplicate(tmp_path):
    (tmp_path / "out.json").write_text("{}")
    p = _plan()
    p["tasks"] += [{"id": "B", "track": "x", "title": "dup", "status": "oops", "deps": ["Z"]}]
    msgs = " | ".join(R.validate(p, tmp_path))
    assert "duplicate task id B" in msgs and "status 'oops'" in msgs and "unknown dependency Z" in msgs


def test_done_without_evidence_is_rejected(tmp_path):
    p = _plan()
    p["tasks"][0]["evidence"] = []
    assert any("done without evidence" in e for e in R.validate(p, tmp_path))


def test_ready_lists_only_tasks_whose_dependencies_are_done():
    assert [t["id"] for t in R.ready(_plan())] == ["B"]


def test_status_page_counts_and_hours():
    text = R.render_status(_plan())
    assert "Can start now" in text and "**B**" in text and "Estimated hours still open: 3 on a CPU (work and short jobs), 0 GPU hours." in text


def test_ledger_resolves_json_csv_and_marks_missing_pending(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps({"a": {"b": [0.25, 0.5]}, "v": "x"}))
    (tmp_path / "t.csv").write_text("cell,m,m_sd\nu,0.5,0.01\nw,0.7,0.02\n")
    assert R.resolve({"source": "r.json", "path": ["a", "b", 1]}, tmp_path) == 0.5
    assert R.resolve({"source": "t.csv", "where": {"cell": "w"}, "column": "m"}, tmp_path) == 0.7
    assert R.resolve({"source": "missing.json", "path": ["a"]}, tmp_path) is None
    assert R.resolve({"source": "r.json", "path": ["nope"]}, tmp_path) is None
    ledger = {"groups": [{"title": "G", "metrics": [
        {"label": "csv", "source": "t.csv", "where": {"cell": "u"}, "column": "m", "sd": "m_sd"},
        {"label": "gone", "source": "missing.json", "path": ["a"]}]}]}
    text = R.render_metrics(ledger, tmp_path)
    assert "| csv | 0.500 ± 0.010 |" in text and "| gone | PENDING |" in text


def test_unknown_fields_are_rejected_as_probable_yaml_comma_mistakes(tmp_path):
    p = _plan()
    p["tasks"][1]["verified"] = None
    del p["tasks"][2]["title"]
    msgs = " | ".join(R.validate(p, tmp_path))
    assert "unknown field 'verified'" in msgs and "missing field 'title'" in msgs
    assert R.validate_ledger({"groups": [{"title": "g", "metrics": [{"label": "x", "source": "a.json", "path": ["k"], "shared": None}]}]})


def _decided_plan():
    p = _plan()
    p["decisions"] = [{"id": "Q1", "question": "which tiers?", "status": "open", "recommendation": "abs only"},
                      {"id": "Q2", "question": "which models?", "status": "settled", "answer": "RotatE", "dec": "DEC-900", "date": "2026-12-26"}]
    p["tasks"][1].update({"needs": ["Q1", "Q2"], "uses": ["tool.py"], "how": ["run it"]})
    return p


def test_a_task_cannot_start_while_a_decision_it_needs_is_open(tmp_path):
    (tmp_path / "out.json").write_text("{}")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "decisions.md").write_text("| DEC-900 | x |")
    p = _decided_plan()
    assert R.validate(p, tmp_path) == []  # B is todo: waiting is fine
    p["tasks"][1]["status"] = "in_progress"
    msgs = " | ".join(R.validate(p, tmp_path))
    assert "B: in_progress while decision(s) Q1 are still open" in msgs and "tooling does not exist: tool.py" in msgs
    p["decisions"][0].update({"status": "settled", "answer": "abs", "dec": "DEC-900", "date": "2026-12-26"})
    (tmp_path / "tool.py").write_text("")
    assert R.validate(p, tmp_path) == []


def test_a_settled_decision_must_be_recorded_in_the_decision_log(tmp_path):
    (tmp_path / "out.json").write_text("{}")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "decisions.md").write_text("| DEC-001 | x |")
    p = _decided_plan()
    assert any("DEC-900 is not in docs/decisions.md" in e for e in R.validate(p, tmp_path))
    p["decisions"][1].pop("answer")
    assert any("settled without 'answer'" in e for e in R.validate(p, tmp_path))
    p["tasks"][1]["needs"] = ["Q9"]
    assert any("unknown decision Q9" in e for e in R.validate(p, tmp_path))


def test_work_handed_to_a_gpu_person_must_say_how(tmp_path):
    (tmp_path / "out.json").write_text("{}")
    p = _plan()
    p["tasks"][1]["compute"] = "gpu"
    assert any("B: runs on gpu but has no `how`" in e for e in R.validate(p, tmp_path))
    p["tasks"][1]["how"] = ["step", ""]
    assert any("how must be a list of non-empty strings" in e for e in R.validate(p, tmp_path))


def test_compute_names_hardware_not_a_platform(tmp_path):
    (tmp_path / "out.json").write_text("{}")
    p = _plan()
    p["tasks"][1]["compute"] = "colab"
    assert any("compute 'colab' not in ('cpu', 'gpu')" in e for e in R.validate(p, tmp_path))


def test_hardware_and_gpu_hours_are_shown(tmp_path):
    p = _plan()
    p["tasks"][1].update({"compute": "gpu", "est_h": 5, "hw": "one GPU, 8 GB", "how": ["go"]})
    assert "Estimated hours still open: 1 on a CPU (work and short jobs), 5 GPU hours." in R.render_status(p, tmp_path)
    how = R.render_howto(p, tmp_path)
    assert "about 5 GPU hours" in how and "Hardware: one GPU, 8 GB" in how


def test_ready_and_waiting_distinguish_decisions_and_missing_tooling(tmp_path):
    p = _decided_plan()
    assert R.ready(p, tmp_path) == []  # B waits on Q1 and on tool.py
    held = R.waiting_on_decision_or_tooling(p, tmp_path)
    assert [t["id"] for t, _ in held] == ["B"] and held[0][1]["decisions"] == ["Q1"] and held[0][1]["tooling"] == ["tool.py"]
    p["decisions"][0]["status"] = "settled"
    (tmp_path / "tool.py").write_text("")
    assert [t["id"] for t in R.ready(p, tmp_path)] == ["B"]


def test_status_and_howto_pages_show_decisions_and_readiness(tmp_path):
    p = _decided_plan()
    status = R.render_status(p, tmp_path)
    assert "## Decisions" in status and "| Q1 | which tiers? | **open** | abs only | B |" in status
    assert "Ready except for a decision or missing tooling" in status and "decision Q1; not built yet: tool.py" in status
    how = R.render_howto(p, tmp_path)
    assert "## B: b" in how and "**WAITING**" in how and "1. run it" in how and "`tool.py` (not built yet)" in how
    assert "## A:" not in how  # done tasks are not instructions


def test_real_plan_is_consistent_and_generated_pages_are_current():
    assert R.validate(R.load_yaml("plan.yaml")) == [] and R.validate_ledger(R.load_yaml("ledger.yaml")) == []
    assert R.main(["--check"]) == 0, "run `python -m polarity.tracking.render` and commit docs/status/"
