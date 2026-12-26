"""Run one of the project's GPU commands on Modal and bring the results back.  Optional: nothing in the repository depends on it.

    modal run tools/modal_run.py --task plan                    # worst-case cost of each task, no cloud call
    modal run tools/modal_run.py --task selftest                # CPU only: build the image, pull the data, preflight (cents)
    modal run tools/modal_run.py --task bench                   # one epoch of the full preset on each GPU type: seconds and $ per epoch
    modal run tools/modal_run.py --task a2 --gpus L4            # task A2 on one GPU: epoch timing and the 40-epoch convergence cell

Every call clones the *pushed* branch at the commit you have checked out (it refuses a commit that is not on the remote, so
results can be traced to code anyone can read), pulls release 1.0 from its public GitHub release, runs the commands exactly as
in docs/runbook.md, packs the results with `python -m polarity.results pack`, and returns the archive to ./modal_results/.
Unpack it with `python -m polarity.results unpack <archive>`. Nothing is stored in the cloud afterwards. Each task has a hard
time limit, and `--max-usd` (default 5) refuses to start a task whose worst case costs more.

Prices are Modal's published per-second rates (modal.com/pricing, read 2026-12-26) plus the CPU and memory asked for here.
The bill on the Modal dashboard is the authority; these numbers are for choosing.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

REPO_URL = "https://github.com/dmunish/deep-learning.git"
BRANCH = "phase-3"
CPU, MEMORY_MIB = 2, 12288  # physical cores and memory per container (task A2 asks for 12 GB of RAM)
# USD per second, GPU only (modal.com/pricing)
GPU_USD_PER_S = {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553, "A100-40GB": 0.000608,
                 "A100-80GB": 0.000747, "H100": 0.001192}
CPU_USD_PER_CORE_S, MEM_USD_PER_GIB_S = 0.0000131, 0.00000222
BENCH_GPUS = "T4,L4,A10,L40S,A100-40GB"
# hard limits (seconds): the container is stopped when one is reached
LIMIT = {"selftest": 900, "bench": 1500, "a2": 7200}


def rate_per_s(gpu: str | None) -> float:
    """USD per second of one container with this GPU (None: CPU only)."""
    return (GPU_USD_PER_S[gpu] if gpu else 0.0) + CPU * CPU_USD_PER_CORE_S + MEMORY_MIB / 1024 * MEM_USD_PER_GIB_S


def _local_commit() -> str:
    """The commit to run: HEAD, which must already be on the remote (the container clones it from there)."""
    if os.environ.get("POLARITY_COMMIT"):
        return os.environ["POLARITY_COMMIT"]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        remote = subprocess.run(["git", "branch", "-r", "--contains", head], capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
    if not remote:
        raise SystemExit(f"commit {head[:10]} is not on the remote: push first, the container clones it from GitHub")
    return head


COMMIT = _local_commit()
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .env({"POLARITY_COMMIT": COMMIT})
    .run_commands(f"git clone --branch {BRANCH} {REPO_URL} /repo && cd /repo && git checkout -q {COMMIT or BRANCH}",
                  "cd /repo && pip install -e '.[kge]'")  # torch from PyPI is the CUDA build on Linux
)
app = modal.App("polarity-gpu")


# ----------------------------------------------------------------------------- inside the container


def _sh(cmd: str, log: list, cwd: str = "/repo", must: bool = True) -> str:
    t0 = time.time()
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout[-3000:], flush=True)
    log.append({"cmd": cmd, "seconds": round(time.time() - t0, 1), "rc": p.returncode})
    if must and p.returncode:
        raise RuntimeError(f"`{cmd}` failed ({p.returncode}); last output:\n{p.stdout[-1500:]}")
    return p.stdout


def _get_data(release: str, log: list) -> None:
    """The release and the Open Targets snapshots from the public GitHub release (hash-checked on unpacking)."""
    import urllib.request

    base = f"https://github.com/dmunish/deep-learning/releases/download/data-{release}/"
    for name in (f"release-{release}.tar.gz", f"ot-snapshots-{release}.tar.gz"):
        urllib.request.urlretrieve(base + name, f"/tmp/{name}")
    _sh(f"python -c \"from pathlib import Path; from polarity.data import hub; "
        f"print(hub.unpack_release(Path('/tmp/release-{release}.tar.gz'), '{release}')); "
        f"print(hub.unpack_ot(Path('/tmp/ot-snapshots-{release}.tar.gz')))\"", log)


def _gpu_info(log: list) -> str:
    return _sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", log, must=False).strip()


def _pack(release: str, only: str, log: list) -> bytes:
    _sh(f"python -m polarity.results pack --release {release} --only {only} --out /tmp/out.tar.gz", log)
    return Path("/tmp/out.tar.gz").read_bytes()


def _job(task: str, release: str, gpu: str | None) -> dict:
    t0 = time.time()
    log: list = []
    info = {"task": task, "gpu": gpu, "gpu_seen": _gpu_info(log) if gpu else "", "commit": COMMIT, "release": release}
    _get_data(release, log)
    device = "cuda" if gpu else "cpu"
    _sh(f"python -m polarity.check --release {release} --device {device}", log)
    info["preflight"] = "ok"
    info["git_status"] = _sh("git status --porcelain", log, must=False).strip()  # anything listed here makes results say "uncommitted changes"
    out: dict = {}
    if task == "bench":  # the project's own epoch benchmark, twice: the second run is the one without start-up costs
        for k in (1, 2):
            _sh(f"python -m polarity.models.kge.cli epoch-bench --preset full --device cuda --no-temporal "
                f"--out results/{release}/modal_gpu_bench/{gpu}_run{k}", log)
        out["epoch_bench"] = [json.loads(Path(f"/repo/results/{release}/modal_gpu_bench/{gpu}_run{k}/epoch_bench.json").read_text()) for k in (1, 2)]
        info["archive"] = _pack(release, "modal_gpu_bench", log)
    elif task == "a2":
        _sh(f"python -m polarity.models.kge.cli epoch-bench --preset full --device cuda --no-temporal --out results/{release}/a2_epoch_bench", log)
        _sh(f"python -m polarity.models.kge.cli grid --stage 1 --only uniform_joint --preset full --epochs 40 --device cuda "
            f"--no-temporal --out results/{release}/a2_convergence", log)
        info["archive"] = _pack(release, "a2_epoch_bench", log)
        info["archive_convergence"] = _pack(release, "a2_convergence", log)
    info |= out | {"steps": log, "container_seconds": round(time.time() - t0, 1)}
    return info


def _register(task: str, gpu: str | None):
    name = f"{task}_{(gpu or 'cpu').lower().replace('-', '_')}"

    def fn(release: str = "1.0") -> dict:
        return _job(task, release, gpu)

    return app.function(image=image, gpu=gpu, cpu=CPU, memory=MEMORY_MIB, timeout=LIMIT[task], name=name, serialized=False)(
        _named(fn, name))


def _named(fn, name):
    fn.__name__ = fn.__qualname__ = name
    globals()[name] = fn  # Modal finds a function in the container by its module-level name
    return fn


selftest = _register("selftest", None)
BENCH = {g: _register("bench", g) for g in BENCH_GPUS.split(",")}
A2 = {g: _register("a2", g) for g in ("T4", "L4", "A10", "L40S", "A100-40GB")}


# ----------------------------------------------------------------------------- on your machine


def _worst_case(task: str, gpus: list[str | None]) -> float:
    return sum(LIMIT[task] * rate_per_s(g) for g in gpus)


def _save(archive: bytes, name: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    f = out / name
    f.write_bytes(archive)
    return f


@app.local_entrypoint()
def main(task: str = "plan", gpus: str = BENCH_GPUS, release: str = "1.0", max_usd: float = 5.0, out: str = "modal_results"):
    plan = {"selftest": [None], "bench": gpus.split(","), "a2": gpus.split(",")}
    print(f"commit {COMMIT[:10] or '(none)'} on {BRANCH}; release {release}; container {CPU} cores, {MEMORY_MIB // 1024} GiB")
    for t, g in plan.items():
        print(f"  worst case if every limit is reached, {t:<9} on {','.join(map(str, g)):<32} ${_worst_case(t, g):5.2f}")
    if task == "plan":
        return
    worst = _worst_case(task, plan[task])
    if worst > max_usd:
        raise SystemExit(f"worst case ${worst:.2f} is over --max-usd {max_usd}")
    if task == "selftest":
        r = selftest.remote(release)
        print(json.dumps({k: v for k, v in r.items() if k != "archive"}, indent=1)[:2000])
        return
    table = BENCH if task == "bench" else A2
    calls = {g: table[g].spawn(release) for g in plan[task]}  # all GPU types at once: the bill is the same, the wait is shorter
    rows = []
    for g, call in calls.items():
        r = call.get()
        _save(r["archive"], f"{task}_{g}.tar.gz", Path(out))
        if "archive_convergence" in r:
            _save(r["archive_convergence"], f"{task}_{g}_convergence.tar.gz", Path(out))
        best = min(b["seconds_per_epoch"] for b in r.get("epoch_bench", [{"seconds_per_epoch": float("nan")}]))
        rows.append({"gpu": g, "seen": r["gpu_seen"], "seconds_per_epoch": round(best, 1),
                     "peak_gpu_gb": r.get("epoch_bench", [{}])[-1].get("peak_gpu_gb"), "usd_per_s": rate_per_s(g),
                     "usd_per_epoch": round(best * rate_per_s(g), 4), "container_seconds": r["container_seconds"],
                     "approx_usd_this_run": round(r["container_seconds"] * rate_per_s(g), 3)})
    rows.sort(key=lambda r: r["usd_per_epoch"])
    (Path(out)).mkdir(exist_ok=True)
    (Path(out) / f"{task}_summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{'GPU':<11}{'s/epoch':>9}{'GB peak':>9}{'$/epoch':>10}{'$/1000 epochs':>15}{'run cost':>10}")
    for r in rows:
        print(f"{r['gpu']:<11}{r['seconds_per_epoch']:>9}{str(r['peak_gpu_gb']):>9}{r['usd_per_epoch']:>10.4f}{1000 * r['usd_per_epoch']:>15.2f}{r['approx_usd_this_run']:>10.3f}")
