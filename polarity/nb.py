"""Helpers for the hand-off notebooks (``notebooks/*.ipynb``): run a project command, stop at the first failure.

A notebook cell should do one visible thing. These helpers keep the cells short and keep the logic here, where it is
tested, instead of copied into notebook JSON. Every command runs in this repository with the same Python as the notebook.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from polarity.core import config, paths

PREFLIGHT_OK = "preflight ok"


class StepFailed(RuntimeError):
    """A step failed; the message says what to do (stop, and send the output of the cell)."""


def use_release(release: str) -> Path:
    """Make ``release`` the active release for this notebook and every command it starts; returns its folder."""
    os.environ[paths.ENV_VERSION] = release
    config.reload()
    return paths.release_dir(release)


def run(module: str, *args: str | Path | int, check: bool = True) -> int:
    """``python -m module args`` with its output shown as it is produced. Raises ``StepFailed`` on a non-zero exit."""
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("$", " ".join(cmd[1:]), flush=True)
    proc = subprocess.Popen(cmd, cwd=config.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    code = proc.wait()
    if check and code != 0:
        raise StepFailed(f"`{module}` exited with code {code}. Stop here: do not rerun other cells. "
                         "Send the output of this cell to whoever gave you this notebook.")
    run.last_output = "".join(lines)  # type: ignore[attr-defined]
    return code


def preflight(task: str | None, device: str) -> None:
    """Run ``polarity.check`` (for ``task`` if one is given) and require it to end with 'preflight ok'.

    A smoke run passes no task: it checks the machine, the release and the config, but does not wait on the plan's
    dependencies (the plan's smoke task also covers the LLM probe, which needs things the notebook's runner does not).
    """
    run("polarity.check", *(["--task", task] if task else []), "--device", device)
    if PREFLIGHT_OK not in getattr(run, "last_output", ""):
        raise StepFailed(f"the preflight for {task or 'this machine'} did not say {PREFLIGHT_OK!r}. Stop here and send the output.")


def pull(release: str) -> None:
    """Get the released data and the Open Targets snapshots the temporal test needs, checked against their hashes."""
    run("polarity.data.hub", "pull", "--version", release)


def pack(release: str, only: Sequence[str] | None = None) -> None:
    """Bundle the results to send back; prints the archive path and its sha256."""
    args: list[str | Path] = ["pack", "--release", release]
    if only:
        args += ["--only", *only]
    run("polarity.results", *args)
