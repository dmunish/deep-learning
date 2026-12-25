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
    assert "Can start now" in text and "**B**" in text and "Total estimated hours still open: 3" in text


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


def test_real_plan_is_consistent_and_generated_pages_are_current():
    assert R.validate(R.load_yaml("plan.yaml")) == [] and R.validate_ledger(R.load_yaml("ledger.yaml")) == []
    assert R.main(["--check"]) == 0, "run `python -m polarity.tracking.render` and commit docs/status/"
