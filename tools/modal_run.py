"""Run one of the project's GPU commands on Modal and bring the results back.  Optional: nothing in the repository depends on it.

    modal run tools/modal_run.py --task plan                    # worst-case cost of each task, no cloud call
    modal run tools/modal_run.py --task selftest                # CPU only: build the image, pull the data, preflight (cents)
    modal run tools/modal_run.py --task bench                   # one epoch of the full preset on each GPU type: seconds and $ per epoch
    modal run tools/modal_run.py --task a2 --gpus L4            # task A2 on one GPU: epoch timing and the 40-epoch convergence cell
    modal run tools/modal_run.py --task x1 --max-usd 16         # task X1: stage 1 of the KGE grid, one T4 per cell, all cells at once
    modal run tools/modal_run.py --task x1 --cells uniform_joint,pu_indonly_a0.05   # only these cells (to split a grid between two workspaces)
    modal run tools/modal_run.py --task x1 --cells uniform_joint --preset smoke     # a few-minute trial of the whole path: its own folder, a few cents

Every call clones the *pushed* branch at the commit you have checked out (it refuses a commit that is not on the remote, so
results can be traced to code anyone can read), pulls release 1.0 from its public GitHub release, runs the commands exactly as
in docs/runbook.md, packs the results with `python -m polarity.results pack`, and returns the archive to ./modal_results/.
Unpack it with `python -m polarity.results unpack <archive>`. Each task has a hard time limit, and `--max-usd` (default 5)
refuses to start a task whose worst case costs more.

Task x1 runs one cell of the stage-1 grid on each machine (they are independent), so the wait is one run, not 26: Modal's free
plan runs 10 GPUs at a time and queues the rest. Each finished cell is packed onto the Modal volume `polarity-results` (free
below 1 TiB) before anything is sent back, then downloaded and unpacked into results/<release>/ here; the table of the whole
stage is rebuilt from the run folders (`kge.cli tables`). If this process dies, run the same command again: cells already
unpacked are skipped, cells already on the volume are downloaded instead of rerun, only the rest is started. Everything
else (a task, a volume) belongs to the workspace of the active profile (`modal profile list`, `modal profile activate NAME`):
the same command works unchanged on another workspace, which creates its own volume.

Prices are Modal's published per-second rates (modal.com/pricing, read 2026-12-26) plus the CPU and memory asked for here.
The bill on the Modal dashboard is the authority; these numbers are for choosing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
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
LIMIT = {"selftest": 900, "bench": 1500, "a2": 7200, "x1": 2700}  # x1: one cell takes about 22 minutes on a T4; A2's slow machine took 43
VOLUME_NAME, VOLUME_PATH = "polarity-results", "/vol"
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)  # per workspace; finished archives wait here until downloaded


def x1_folder(preset: str) -> str:
    """Where X1's runs go under results/<release>/: the notebook's folders for the real run and for the smoke trial."""
    return "trial_kge" if preset == "smoke" else "neg_sampling_grid"


def x1_volume_folder(preset: str) -> str:
    return f"x1{'_smoke' if preset == 'smoke' else ''}/{COMMIT[:10]}"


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


def _job(task: str, release: str, gpu: str | None, cell: str = "", preset: str = "") -> dict:
    t0 = time.time()
    log: list = []
    info = {"task": task, "gpu": gpu, "gpu_seen": _gpu_info(log) if gpu else "", "commit": COMMIT, "release": release, "cell": cell}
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
    elif task == "x1":  # the notebook's stage-1 command for one cell; the folder is the notebook's own, so results merge
        from polarity.core import arms, config, paths  # the container has the repository installed

        split, seed = arms.selection_split(), arms.seeds()[0]
        preset = preset or config.section("training")["kge"]["default_preset"]
        folder = f"results/{release}/{x1_folder(preset)}"  # the notebook's own folders: a trial (preset smoke) never lands in the real one
        _sh(f"python -m polarity.models.kge.cli grid --stage 1 --bench {paths.release_dir(release)} --device cuda "
            f"--preset {preset} --split {split} --out {folder} --only {cell}", log)
        res = json.loads(Path(f"/repo/{folder}/stage1/{cell}_s{seed}/result.json").read_text(encoding="utf-8"))
        out["x1"] = {"epochs_run": res["epochs_run"], "best_epoch": res["best"]["epoch"], "train_seconds": round(res["seconds"], 1),
                     "val_hits_at_10": res["metrics"]["val"]["hits_at_10"], "val_polarity_auroc": res["metrics"]["val"]["polarity_auroc"]}
        _sh(f"rm -f {folder}/stage1/grid_results.csv {folder}/stage1/grid_results_cal.csv", log)  # one cell here: the table is rebuilt from all of them
        archive = _pack(release, x1_folder(preset), log)
        dest = Path(VOLUME_PATH) / x1_volume_folder(preset)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{cell}.tar.gz").write_bytes(archive)
        VOLUME.commit()
        info["archive_mb"] = round(len(archive) / 1e6, 1)
    info |= out | {"steps": log, "container_seconds": round(time.time() - t0, 1)}
    return info


def _register(task: str, gpu: str | None):
    name = f"{task}_{(gpu or 'cpu').lower().replace('-', '_')}"

    def fn(release: str = "1.0", cell: str = "", preset: str = "") -> dict:
        return _job(task, release, gpu, cell, preset)

    return app.function(image=image, gpu=gpu, cpu=CPU, memory=MEMORY_MIB, timeout=LIMIT[task], name=name, serialized=False,
                        volumes={VOLUME_PATH: VOLUME} if task == "x1" else {})(_named(fn, name))


def _named(fn, name):
    fn.__name__ = fn.__qualname__ = name
    globals()[name] = fn  # Modal finds a function in the container by its module-level name
    return fn


selftest = _register("selftest", None)
BENCH = {g: _register("bench", g) for g in BENCH_GPUS.split(",")}
A2 = {g: _register("a2", g) for g in ("T4", "L4", "A10", "L40S", "A100-40GB")}
X1 = {g: _register("x1", g) for g in ("T4", "L4", "A10")}


# ----------------------------------------------------------------------------- on your machine


def _worst_case(task: str, gpus: list[str | None]) -> float:
    return sum(LIMIT[task] * rate_per_s(g) for g in gpus)


def _save(archive: bytes, name: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    f = out / name
    f.write_bytes(archive)
    return f


def _venv_python() -> str:
    """The project's own Python (with polars, torch and the polarity package); `modal run` itself may use another."""
    for cand in (Path(".venv/Scripts/python.exe"), Path(".venv/bin/python")):
        if cand.exists():
            return str(cand)
    return sys.executable


def _x1_grid() -> dict:
    """The stage-1 cells, the seed and the split, read from the repository here (the same code the containers run)."""
    code = ("import json; from polarity.core import arms; from polarity.models.kge import grid; "
            "from polarity.models.kge.trainer import TrainConfig; "
            "print(json.dumps({'cells': [c[0] for c in grid.neg_sampling_grid(TrainConfig())], "
            "'seed': arms.seeds()[0], 'split': arms.selection_split()}))")
    r = subprocess.run([_venv_python(), "-c", code], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"could not read the stage-1 grid with {_venv_python()}:\n{r.stderr[-800:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def _volume_cells(folder: str) -> set[str]:
    try:
        return {Path(e.path).name.removesuffix(".tar.gz") for e in VOLUME.listdir(folder)}
    except Exception:  # the folder does not exist yet: nothing finished before
        return set()


class _Lock:
    """One launcher at a time writes into results/ (two workspaces may run together): a lock file, waited for up to 10 minutes."""

    def __init__(self, folder: str):
        self.path = Path(folder) / ".unpack.lock"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        for _ in range(600):
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                time.sleep(1)
        raise SystemExit(f"{self.path} has been held for 10 minutes; if no other launcher is running, delete it")

    def __exit__(self, *exc):
        os.close(self.fd)
        self.path.unlink(missing_ok=True)


def _run_x1(release: str, gpu: str, cells: str, max_usd: float, out: str, preset: str = "") -> None:
    if gpu not in X1:
        raise SystemExit(f"--gpu {gpu}: x1 is set up for {', '.join(X1)}")
    grid = _x1_grid()
    names = [c for c in cells.split(",") if c] or grid["cells"]
    unknown = sorted(set(names) - set(grid["cells"]))
    if unknown:
        raise SystemExit(f"no such stage-1 cell {unknown}; the grid has: {', '.join(grid['cells'])}")
    stage = Path("results") / release / x1_folder(preset) / "stage1"
    have = [c for c in names if (stage / f"{c}_s{grid['seed']}" / "result.json").exists()]
    folder = x1_volume_folder(preset)
    waiting = _volume_cells(folder)
    fetch = [c for c in names if c not in have and c in waiting]
    run = [c for c in names if c not in have and c not in waiting]
    worst = len(run) * LIMIT["x1"] * rate_per_s(gpu)
    print(f"x1 on {gpu}{' (smoke trial, folder ' + x1_folder(preset) + ')' if preset else ''}: {len(names)} cells; {len(have)} already here, {len(fetch)} finished earlier on the volume, {len(run)} to run")
    print(f"  worst case for the {len(run)} to run, if each hits its {LIMIT['x1'] // 60}-minute limit: ${worst:.2f} (expected about 60% of that or less)")
    if worst > max_usd:
        raise SystemExit(f"worst case ${worst:.2f} is over --max-usd {max_usd}")
    calls = {c: X1[gpu].spawn(release, c, preset) for c in run}  # all at once: Modal runs as many as the plan allows and queues the rest
    done, failed, rows, unpacked = [], {}, {}, []

    def take(c: str) -> None:  # download the archive from the volume and unpack it here
        dest = Path(out) / "x1" / f"{c}.tar.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            for chunk in VOLUME.read_file(f"{folder}/{c}.tar.gz"):
                fh.write(chunk)
        with _Lock(out):
            p = subprocess.run([_venv_python(), "-m", "polarity.results", "unpack", str(dest)], capture_output=True, text=True)
            if p.returncode == 0:
                subprocess.run([_venv_python(), "-m", "polarity.models.kge.cli", "tables", "--out", str(stage)], capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()
        print(f"  unpack {c}: {'ok' if p.returncode == 0 else 'FAILED'}  {tail[-1][:160] if tail else ''}", flush=True)
        done.append(c)
        if p.returncode == 0:
            unpacked.append(c)

    for c in fetch:
        take(c)
    for c, call in calls.items():
        try:
            r = call.get()
        except Exception as e:  # one failed cell does not stop the others; its archive is simply not there
            failed[c] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"  FAILED {c}: {failed[c]}", flush=True)
            continue
        rows[c] = r
        print(f"  finished {c}: {r['container_seconds'] / 60:.1f} min, about ${r['container_seconds'] * rate_per_s(gpu):.2f}", flush=True)
        take(c)
    total = sum(r["container_seconds"] * rate_per_s(gpu) for r in rows.values())
    print(f"\n{'cell':<32}{'epochs':>7}{'best':>6}{'val hits@10':>13}{'val AUROC':>11}{'minutes':>9}")
    for c in names:
        f = stage / f"{c}_s{grid['seed']}" / "result.json"
        if not f.exists():
            print(f"{c:<32}{'missing':>7}")
            continue
        res = json.loads(f.read_text(encoding="utf-8"))
        v = res["metrics"]["val"]
        print(f"{c:<32}{res['epochs_run']:>7}{res['best']['epoch']:>6}{v['hits_at_10']:>13.3f}{v['polarity_auroc']:>11.3f}{res['seconds'] / 60:>9.1f}")
    print(f"\n{len(unpacked)} of {len(names) - len(have)} new cells unpacked; about ${total:.2f} billed for this call (the dashboard is the authority)")
    if failed or len(unpacked) < len(done):
        print("to retry the rest, run the same command again: finished cells are not rerun")
        raise SystemExit(1)


@app.local_entrypoint()
def main(task: str = "plan", gpus: str = BENCH_GPUS, release: str = "1.0", max_usd: float = 5.0, out: str = "modal_results",
         gpu: str = "T4", cells: str = "", preset: str = ""):
    n_x1 = len(cells.split(",")) if cells else 26  # the stage-1 grid has 26 cells (the run itself reads them)
    plan = {"selftest": [None], "bench": gpus.split(","), "a2": gpus.split(","), "x1": [gpu] * n_x1}
    print(f"commit {COMMIT[:10] or '(none)'} on {BRANCH}; release {release}; container {CPU} cores, {MEMORY_MIB // 1024} GiB")
    for t, g in plan.items():
        print(f"  worst case if every limit is reached, {t:<9} on {','.join(map(str, g)):<32} ${_worst_case(t, g):5.2f}")
    if task == "plan":
        return
    worst = _worst_case(task, plan[task])
    if worst > max_usd:
        raise SystemExit(f"worst case ${worst:.2f} is over --max-usd {max_usd}")
    if task == "x1":
        return _run_x1(release, gpu, cells, max_usd, out, preset)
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
