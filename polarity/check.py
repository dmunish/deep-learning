"""Pre-flight: run this before starting any task, on the machine that will do the work.

    python -m polarity.check                      environment, release and results are consistent
    python -m polarity.check --task X1            ... and task X1 is allowed to start (dependencies done, decisions
                                                   settled, tooling built); prints its steps from plan/plan.yaml
    python -m polarity.check --device cuda        ... and a GPU is visible

Exit status 1 when anything fails, so a notebook can stop at its first cell. It checks the things that have caused
silent drift: a release that does not match its manifest, results from another build in the same folder, a temporal
test without its snapshots, work started before a decision was settled, a different config than the others used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from polarity.core import config, paths, provenance
from polarity.tracking import render as plan_mod

OK, WARN, FAIL = "ok", "warn", "FAIL"


def _release_checks(release: str | None) -> list[tuple[str, str, str]]:
    from polarity.data import hub

    rel = paths.release_dir(release)
    if not (rel / "manifest.json").exists():
        return [(f"release {rel.name}", FAIL, f"{rel} has no manifest.json: run `python -m polarity.data.hub pull`")]
    bad = [f for f, ok in hub.verify_release(release).items() if not ok]
    absent = [f for f in bad if not (rel / f).is_file()]
    stamp = provenance.release_stamp(rel)
    if absent:
        detail = f"{len(absent)} of the release's files are not on this machine: run `python -m polarity.data.hub pull`"
    elif bad:
        detail = f"files that do not match the manifest: {bad}"
    else:
        detail = f"all files match manifest {stamp['manifest_sha256'][:12]}"
    out = [(f"release {rel.name}", FAIL if bad else OK, detail)]
    import json

    leak = json.loads((rel / "manifest.json").read_text(encoding="utf-8")).get("leakage_all_pass")
    out.append(("leakage checks", OK if leak else FAIL, "all passed at build time" if leak else "the build recorded a leakage failure"))
    return out


def _temporal_check() -> tuple[str, str, str]:
    from polarity.experiments import prospective

    if not prospective.temporal_enabled():
        return ("temporal test", OK, "switched off in config/training.yaml")
    v = config.section("sources")["sources"]["open_targets"]["versions"]
    missing = [f"warn_{x}.parquet" for x in (v["old"], v["new"]) if not (paths.external_dir() / "ot" / f"warn_{x}.parquet").exists()]
    return ("temporal test", FAIL if missing else OK,
            f"Open Targets snapshots missing in {paths.external_dir() / 'ot'}: {missing}; run `python -m polarity.data.hub pull`" if missing else "Open Targets snapshots present")


def _device_check(device: str) -> tuple[str, str, str]:
    if device == "cpu":
        return ("device", OK, "cpu")
    try:
        import torch
    except ImportError:
        return ("device", FAIL, "torch is not installed")
    if device.startswith("cuda") and not torch.cuda.is_available():
        return ("device", FAIL, "cuda requested but no GPU is visible on this machine")
    name = torch.cuda.get_device_name(0) if device.startswith("cuda") else device
    return ("device", OK, f"{name}, torch {torch.__version__}")


def _task_checks(task_id: str, plan: dict[str, Any]) -> tuple[list[tuple[str, str, str]], dict[str, Any] | None]:
    task = next((t for t in plan["tasks"] if t["id"] == task_id), None)
    if task is None:
        return [(f"task {task_id}", FAIL, "no such task in plan/plan.yaml")], None
    b = plan_mod.blockers(task, plan)
    out = [(f"task {task_id}", WARN if task["status"] == "done" else OK, f"status {task['status']}")]
    if b["deps"]:
        out.append(("dependencies", FAIL, f"finish first: {', '.join(b['deps'])}"))
    if b["decisions"]:
        out.append(("decisions", FAIL, f"not settled yet: {', '.join(b['decisions'])} (see docs/status/STATUS.md)"))
    if b["tooling"]:
        out.append(("tooling", FAIL, f"not built yet: {', '.join(b['tooling'])}"))
    if not any(b.values()):
        out.append(("plan gates", OK, "dependencies done, decisions settled, tooling present"))
    return out, task


def run_checks(*, task: str | None = None, release: str | None = None, device: str = "cpu") -> tuple[list[tuple[str, str, str]], dict[str, Any] | None]:
    rows: list[tuple[str, str, str]] = []
    g = provenance.git_state()
    rows.append(("code", WARN if g["git_dirty"] else OK,
                 f"commit {str(g['git_commit'])[:10]}" + (" with uncommitted changes: results will say so" if g["git_dirty"] else "")))
    rows.append(_device_check(device))
    rows += _release_checks(release)
    rows.append(_temporal_check())
    problems = provenance.audit_results()
    rows.append(("results folders", FAIL if problems else OK,
                 f"{len(problems)} problem(s), first: {problems[0]}" if problems else "every result is stamped and matches its release"))
    rows.append(("config", OK, ", ".join(f"{k}:{v[:8]}" for k, v in provenance.config_hashes().items())))
    chosen = None
    if task:
        t_rows, chosen = _task_checks(task, plan_mod.load_yaml("plan.yaml"))
        rows += t_rows
    return rows, chosen


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=None)
    ap.add_argument("--release", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    rows, task = run_checks(task=a.task, release=a.release, device=a.device)
    for name, status, detail in rows:
        print(f"{status.upper():5s} {name:18s} {detail}")
    failed = [r for r in rows if r[1] == FAIL]
    if task and task.get("how"):
        print("\nSteps for " + task["id"] + ":")
        for i, s in enumerate(task["how"], 1):
            print(f"  {i}. {s}")
    print("\npreflight failed" if failed else "\npreflight ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
