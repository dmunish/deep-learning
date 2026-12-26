"""Plan and progress tracking from one source of truth.

    python -m polarity.tracking.render            regenerate docs/status/*.md from plan/plan.yaml and plan/ledger.yaml
    python -m polarity.tracking.render --check    exit 1 if the generated pages are stale or the plan is inconsistent

* ``plan/plan.yaml``   decisions, tasks, gates and risks.
    - A task marked ``done`` must name ``evidence`` files that exist.
    - A task lists the decisions it ``needs``; it cannot start (``in_progress``/``done``) while one is still open.
    - A task lists the scripts and notebooks it ``uses``; it cannot start until they exist.
    - A task that needs a GPU must carry ``how``: the steps, rendered into ``docs/status/HOWTO.md``. Every task states
      ``compute`` (cpu or gpu), ``est_h`` (hours; GPU hours for a gpu task) and, when it matters, ``hw`` (minimum hardware).
* ``plan/ledger.yaml`` every number we quote, each tied to a result file and a selector; missing values render as
  PENDING. Nothing is typed by hand, so a stale number cannot survive a rerun.
Edit the YAML, never the generated pages.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from polarity.core import config

TASK_KEYS = {"id", "track", "title", "status", "owner", "est_h", "compute", "deps", "evidence", "notes",
             "needs", "uses", "how", "produces", "hw"}
DECISION_KEYS = {"id", "question", "why", "recommendation", "current", "status", "answer", "dec", "date", "owner"}
DECISION_STATUSES = ("open", "settled")
COMPUTE = ("cpu", "gpu")
HANDOFF_COMPUTE = ("gpu",)  # work run on a GPU machine by someone else must say how
GATE_KEYS = {"id", "name", "tasks"}
RISK_KEYS = {"id", "title", "impact", "owner", "mitigation", "status", "gate"}
METRIC_KEYS = {"label", "source", "path", "where", "column", "sd", "fmt"}
STATUSES = ("done", "in_progress", "todo", "blocked", "deferred")
ICON = {"done": "DONE", "in_progress": "IN PROGRESS", "todo": "TODO", "blocked": "BLOCKED", "deferred": "DEFERRED"}


def plan_dir() -> Path:
    return config.ROOT / "plan"


def status_dir() -> Path:
    return config.ROOT / "docs" / "status"


def load_yaml(name: str, base: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(((base or plan_dir()) / name).read_text(encoding="utf-8")) or {}


# ----------------------------------------------------------------------------- validation


def validate(plan: dict[str, Any], root: Path | None = None) -> list[str]:
    """Human-readable problems; empty list means the plan is consistent."""
    root = root or config.ROOT
    errors: list[str] = []
    for kind, items, allowed, required in (("task", plan.get("tasks", []), TASK_KEYS, {"id", "track", "title", "status"}),
                                           ("decision", plan.get("decisions", []), DECISION_KEYS, {"id", "question", "status"}),
                                           ("gate", plan.get("gates", []), GATE_KEYS, GATE_KEYS),
                                           ("risk", plan.get("risks", []), RISK_KEYS, {"id", "title"})):
        for it in items:  # unknown keys usually mean an unquoted comma split a flow mapping
            for k in set(it) - allowed:
                errors.append(f"{kind} {it.get('id', '?')}: unknown field {k!r} (unquoted comma in a value?)")
            for k in required - set(it):
                errors.append(f"{kind} {it.get('id', '?')}: missing field {k!r}")
    tasks = plan.get("tasks", [])
    ids = [t["id"] for t in tasks]
    for dup in {i for i in ids if ids.count(i) > 1}:
        errors.append(f"duplicate task id {dup}")
    decisions = plan.get("decisions", [])
    dids = [d["id"] for d in decisions]
    for dup in {i for i in dids if dids.count(i) > 1}:
        errors.append(f"duplicate decision id {dup}")
    log = (root / "docs" / "decisions.md")
    log_text = log.read_text(encoding="utf-8") if log.exists() else ""
    for d in decisions:
        if d.get("status") not in DECISION_STATUSES:
            errors.append(f"decision {d['id']}: status {d.get('status')!r} not in {DECISION_STATUSES}")
        if d.get("status") == "settled":
            for k in ("answer", "dec", "date"):
                if not d.get(k):
                    errors.append(f"decision {d['id']}: settled without {k!r}")
            if d.get("dec") and d["dec"] not in log_text:
                errors.append(f"decision {d['id']}: {d['dec']} is not in docs/decisions.md (record it there first)")
    settled = {d["id"] for d in decisions if d.get("status") == "settled"}
    for t in tasks:
        for q in t.get("needs", []) or []:
            if q not in dids:
                errors.append(f"{t['id']}: unknown decision {q}")
        if t.get("status") in ("in_progress", "done"):
            waiting = [q for q in t.get("needs", []) or [] if q in dids and q not in settled]
            if waiting:
                errors.append(f"{t['id']}: {t['status']} while decision(s) {', '.join(waiting)} are still open")
            absent = [u for u in t.get("uses", []) or [] if not (root / u).exists()]
            if absent:
                errors.append(f"{t['id']}: {t['status']} but its tooling does not exist: {', '.join(absent)}")
        if t.get("compute", "cpu") not in COMPUTE:
            errors.append(f"{t['id']}: compute {t.get('compute')!r} not in {COMPUTE} (name the hardware under hw, not a platform)")
        how = t.get("how")
        if how is not None and (not isinstance(how, list) or not all(isinstance(s, str) and s.strip() for s in how)):
            errors.append(f"{t['id']}: how must be a list of non-empty strings")
        if t.get("compute") in HANDOFF_COMPUTE and t.get("status") != "done" and not how:
            errors.append(f"{t['id']}: runs on {t['compute']} but has no `how` steps for whoever runs it")
    for t in tasks:
        if t.get("status") not in STATUSES:
            errors.append(f"{t['id']}: status {t.get('status')!r} not in {STATUSES}")
        for d in t.get("deps", []) or []:
            if d not in ids:
                errors.append(f"{t['id']}: unknown dependency {d}")
        if t.get("status") == "done":
            ev = t.get("evidence") or []
            if not ev:
                errors.append(f"{t['id']}: done without evidence")
            for e in ev:
                if not (root / e).exists():
                    errors.append(f"{t['id']}: evidence not found: {e}")
    gate_ids = {g["id"] for g in plan.get("gates", [])}
    for g in plan.get("gates", []):
        for tid in g.get("tasks", []):
            if tid not in ids:
                errors.append(f"gate {g['id']}: unknown task {tid}")
    for r in plan.get("risks", []):
        if r.get("gate") and r["gate"] not in gate_ids:
            errors.append(f"risk {r['id']}: unknown gate {r['gate']}")
    return errors


def validate_ledger(ledger: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for g in ledger.get("groups", []):
        for e in g.get("metrics", []):
            for k in set(e) - METRIC_KEYS:
                errors.append(f"ledger {e.get('label', '?')}: unknown field {k!r} (unquoted comma?)")
            if not ({"path"} <= set(e) or {"column", "where"} <= set(e)) or "source" not in e or "label" not in e:
                errors.append(f"ledger {e.get('label', '?')}: needs label, source and either path or where+column")
    return errors


def blockers(task: dict[str, Any], plan: dict[str, Any], root: Path | None = None) -> dict[str, list[str]]:
    """Why a task cannot start: unfinished ``deps``, ``decisions`` still open, ``tooling`` that does not exist yet."""
    root = root or config.ROOT
    done = {t["id"] for t in plan["tasks"] if t["status"] == "done"}
    settled = {d["id"] for d in plan.get("decisions", []) if d.get("status") == "settled"}
    return {"deps": [d for d in task.get("deps") or [] if d not in done],
            "decisions": [q for q in task.get("needs") or [] if q not in settled],
            "tooling": [u for u in task.get("uses") or [] if not (root / u).exists()]}


def ready(plan: dict[str, Any], root: Path | None = None) -> list[dict[str, Any]]:
    """Tasks that can start now: todo, dependencies done, decisions settled, tooling present."""
    return [t for t in plan["tasks"] if t["status"] == "todo" and not any(blockers(t, plan, root).values())]


def waiting_on_decision_or_tooling(plan: dict[str, Any], root: Path | None = None) -> list[tuple[dict[str, Any], dict[str, list[str]]]]:
    """Todo tasks whose dependencies are done but that are held back by an open decision or missing tooling."""
    out = []
    for t in plan["tasks"]:
        if t["status"] == "todo":
            b = blockers(t, plan, root)
            if not b["deps"] and (b["decisions"] or b["tooling"]):
                out.append((t, b))
    return out


# ----------------------------------------------------------------------------- ledger


def _walk(obj: Any, path: Sequence[Any]) -> Any:
    for p in path:
        obj = obj[p]
    return obj


def resolve(entry: dict[str, Any], root: Path | None = None) -> Any | None:
    """Value of one ledger entry, or None when the file or the selector is missing."""
    root = root or config.ROOT
    f = root / entry["source"]
    if not f.exists():
        return None
    try:
        if f.suffix == ".json":
            return _walk(json.loads(f.read_text(encoding="utf-8")), entry["path"])
        if f.suffix == ".csv":
            rows = list(csv.DictReader(f.open(encoding="utf-8")))
            hit = [r for r in rows if all(r.get(k) == str(v) for k, v in entry.get("where", {}).items())]
            return float(hit[0][entry["column"]]) if len(hit) == 1 else None
    except (KeyError, IndexError, ValueError, TypeError):
        return None
    raise ValueError(f"unsupported ledger source {f.suffix}")


def fmt(value: Any, spec: str | None) -> str:
    if value is None:
        return "PENDING"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(value, spec or ".3f")
    return str(value)


def render_metrics(ledger: dict[str, Any], root: Path | None = None) -> str:
    out = ["# Metrics ledger", "", "*Generated by `python -m polarity.tracking.render` from `plan/ledger.yaml`. Do not edit.*", "",
           "Every value is read from the cited result file at render time; `PENDING` means the file or field does not exist yet.", ""]
    for group in ledger.get("groups", []):
        out += [f"## {group['title']}", "", "| Metric | Value | Source |", "|---|---|---|"]
        for e in group["metrics"]:
            sd = e.get("sd")
            val = fmt(resolve(e, root), e.get("fmt"))
            if sd and val != "PENDING":
                s = resolve({**e, **({"path": sd} if "path" in e else {"column": sd})}, root)
                val += f" ± {fmt(s, e.get('fmt'))}" if s is not None else ""
            out.append(f"| {e['label']} | {val} | `{e['source']}` |")
        out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------------- pages


def render_status(plan: dict[str, Any], root: Path | None = None) -> str:
    tasks = plan["tasks"]
    counts = {s: sum(1 for t in tasks if t["status"] == s) for s in STATUSES}
    out = [f"# Status - {plan.get('title', 'plan')}", "", "*Generated from `plan/plan.yaml`. Do not edit.*", "",
           f"Updated {plan.get('updated', '?')}. " + ", ".join(f"{ICON[s].lower()} {n}" for s, n in counts.items() if n) + ".", ""]
    out += ["## Gates", "", "| Gate | Done | Tasks |", "|---|---|---|"]
    by_id = {t["id"]: t for t in tasks}
    for g in plan.get("gates", []):
        n = sum(1 for tid in g["tasks"] if by_id[tid]["status"] in ("done", "deferred"))
        out.append(f"| **{g['id']}** {g['name']} | {n}/{len(g['tasks'])} | {', '.join(g['tasks'])} |")
    decisions = plan.get("decisions", [])
    if decisions:
        needed_by = {d["id"]: [t["id"] for t in tasks if d["id"] in (t.get("needs") or []) and t["status"] != "done"] for d in decisions}
        out += ["", "## Decisions", "",
                "Work that needs a decision does not start until it is settled (recorded in `docs/decisions.md`).", "",
                "| ID | Question | Status | Recommendation or answer | Holds up |", "|---|---|---|---|---|"]
        for d in sorted(decisions, key=lambda d: d["status"] != "open"):
            what = d.get("answer") if d["status"] == "settled" else d.get("recommendation", "")
            ref = f" ({d['dec']})" if d.get("dec") else ""
            out.append(f"| {d['id']} | {d['question']} | **{d['status']}**{ref} | {what} | {', '.join(needed_by[d['id']])} |")
    nxt = ready(plan, root)
    out += ["", "## Can start now", ""] + ([f"- **{t['id']}** {t['title']} ({t.get('owner', '?')}, ~{t.get('est_h', '?')} h, {t.get('compute', 'cpu')})" for t in nxt] or ["- nothing: every open task waits on another"])
    held = waiting_on_decision_or_tooling(plan, root)
    if held:
        out += ["", "## Ready except for a decision or missing tooling", ""]
        for t, b in held:
            why = []
            if b["decisions"]:
                why.append("decision " + ", ".join(b["decisions"]))
            if b["tooling"]:
                why.append("not built yet: " + ", ".join(b["tooling"]))
            out.append(f"- **{t['id']}** {t['title']}: waiting on {'; '.join(why)}")
    for track in dict.fromkeys(t["track"] for t in tasks):
        out += ["", f"## {track}", "", "| ID | Task | Owner | Status | Est. h | Compute | Depends on | Needs |", "|---|---|---|---|---|---|---|---|"]
        for t in (x for x in tasks if x["track"] == track):
            out.append(f"| {t['id']} | {t['title']} | {t.get('owner', '')} | {ICON[t['status']]} | {t.get('est_h', '')} | {t.get('compute', 'cpu')} | {', '.join(t.get('deps') or [])} | {', '.join(t.get('needs') or [])} |")
    open_ = [t for t in tasks if t["status"] in ("todo", "in_progress", "blocked")]
    gpu = sum(float(t.get("est_h") or 0) for t in open_ if t.get("compute") == "gpu")
    cpu = sum(float(t.get("est_h") or 0) for t in open_ if t.get("compute", "cpu") == "cpu")
    out += ["", f"Estimated hours still open: {cpu:g} on a CPU (work and short jobs), {gpu:g} GPU hours.", ""]
    return "\n".join(out)


def render_howto(plan: dict[str, Any], root: Path | None = None) -> str:
    """The page handed to whoever runs a task: what must be true first, the steps, and what to send back."""
    root = root or config.ROOT
    by_id = {t["id"]: t for t in plan["tasks"]}
    decisions = {d["id"]: d for d in plan.get("decisions", [])}
    out = ["# How to do each task", "", "*Generated from `plan/plan.yaml`. Do not edit.*", "",
           "Start a task only when its section says READY. If it says WAITING, do not begin: the decision or the tooling is "
           "missing, and work started now would have to be redone.", ""]
    for t in plan["tasks"]:
        if t["status"] == "done" or not t.get("how"):
            continue
        b = blockers(t, plan, root)
        out += [f"## {t['id']}: {t['title']}", "",
                f"Owner {t.get('owner', '?')} · {t.get('compute', 'cpu').upper()} · about {t.get('est_h', '?')} "
                + ("GPU hours" if t.get("compute") == "gpu" else "hours") + " · " + ("**WAITING**" if any(b.values()) else "**READY**"), ""]
        if t.get("hw"):
            out += [f"Hardware: {t['hw']}", ""]
        if t.get("deps"):
            out.append("Needs finished first: " + ", ".join(f"{d} ({by_id[d]['status']})" for d in t["deps"]))
        if t.get("needs"):
            out.append("Decisions: " + ", ".join(
                f"{q} ({decisions[q]['status']}" + (f": {decisions[q]['answer']}" if decisions[q]["status"] == "settled" else "") + ")"
                for q in t["needs"]))
        if t.get("uses"):
            out.append("Uses: " + ", ".join(f"`{u}`" + ("" if (root / u).exists() else " (not built yet)") for u in t["uses"]))
        out += ["", "Steps:"] + [f"{i}. {s}" for i, s in enumerate(t["how"], 1)]
        if t.get("produces"):
            out += ["", "Produces: " + ", ".join(f"`{x}`" for x in t["produces"])]
        out.append("")
    return "\n".join(out)


def render_risks(plan: dict[str, Any]) -> str:
    out = ["# Risks and fallbacks", "", "*Generated from `plan/plan.yaml`. Do not edit.*", "",
           "| ID | Risk | Impact | Owner | Mitigation / fallback | Status |", "|---|---|---|---|---|---|"]
    for r in plan.get("risks", []):
        out.append(f"| {r['id']} | {r['title']} | {r.get('impact', '')} | {r.get('owner', '')} | {r.get('mitigation', '')} | {r.get('status', 'open')} |")
    return "\n".join(out) + "\n"


def render_all(root: Path | None = None) -> dict[str, str]:
    plan, ledger = load_yaml("plan.yaml"), load_yaml("ledger.yaml")
    errors = validate(plan, root) + validate_ledger(ledger)
    if errors:
        raise SystemExit("plan is inconsistent:\n  " + "\n  ".join(errors))
    return {"STATUS.md": render_status(plan, root), "HOWTO.md": render_howto(plan, root), "RISKS.md": render_risks(plan),
            "METRICS.md": render_metrics(ledger, root) + "\n"}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    pages = render_all()
    sd = status_dir()
    if a.check:
        stale = [n for n, text in pages.items() if not (sd / n).exists() or (sd / n).read_text(encoding="utf-8") != text]
        if stale:
            print("stale generated pages (run `python -m polarity.tracking.render`):", ", ".join(stale))
        return 1 if stale else 0
    sd.mkdir(parents=True, exist_ok=True)
    for n, text in pages.items():
        (sd / n).write_text(text, encoding="utf-8")
    print("wrote", ", ".join(str(sd / n) for n in pages))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
