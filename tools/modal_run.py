"""Run one of the project's GPU commands on Modal and bring the results back.  Optional: nothing in the repository depends on it.

    modal run tools/modal_run.py --task plan                    # worst-case cost of each task, no cloud call
    modal run tools/modal_run.py --task selftest                # CPU only: build the image, pull the data, preflight (cents)
    modal run tools/modal_run.py --task bench                   # one epoch of the full preset on each GPU type: seconds and $ per epoch
    modal run tools/modal_run.py --task a2 --gpus L4            # task A2 on one GPU: epoch timing and the 40-epoch convergence cell
    modal run --detach tools/modal_run.py --task x4 --max-usd 4        # task X4: the two-tower runs, one split and variant (all seeds) per T4
    modal run --detach tools/modal_run.py --task x4 --cells "cold_drug_umap|decoupled,double_cold|decoupled" --max-usd 2   # only those split|variant units
    modal run --detach tools/modal_run.py --task xh --max-usd 4        # the heads ablation of X2, one cell per T4
    modal run --detach tools/modal_run.py --task l1 --max-usd 6        # task L1: the LLM probe's 20-pair smoke test, one model per GPU (needs the Modal secret hf-token)
    modal run --detach tools/modal_run.py --task l2 --max-usd 12       # task L2: the full probe (600 pairs), one model per GPU
    modal run --detach tools/modal_run.py --task x1 --max-usd 16   # task X1 (--detach: the cloud runs go on if this machine goes offline): stage 1 of the KGE grid, one T4 per cell, all cells at once
    modal run tools/modal_run.py --task x1 --shard 0/2          # every second run: the other workspace takes --shard 1/2 (MODAL_PROFILE=name picks it)
    modal run tools/modal_run.py --task x2 --kinds proposed     # task X2's proposed-loss runs: they need no stage-1 result
    modal run tools/modal_run.py --task x2 --kinds stage2       # X2's stage-2 runs: the cells to promote are chosen from the finished stage 1
    modal run tools/modal_run.py --task x1 --cells uniform_joint --preset smoke     # a few-minute trial of the whole path: its own folder, a few cents

Every call clones the *pushed* branch at the commit you have checked out (it refuses a commit that is not on the remote, so
results can be traced to code anyone can read), pulls release 1.0 from its public GitHub release, runs the commands exactly as
in docs/runbook.md, packs the results with `python -m polarity.results pack`, and returns the archive to ./modal_results/.
Unpack it with `python -m polarity.results unpack <archive>`. Each task has a hard time limit, and `--max-usd` (default 5)
refuses to start a task whose worst case costs more.

Tasks x1 and x2 run one cell, split and seed of the KGE grids on each machine (they are independent), so the wait is one run, not 26 or 52: Modal's free
plan runs 10 GPUs at a time and queues the rest. Each finished cell is packed onto the Modal volume `polarity-results` (free
below 1 TiB) before anything is sent back, then downloaded and unpacked into results/<release>/ here; the table of the whole
stage is rebuilt from the run folders (`kge.cli tables`). Use `modal run --detach`: without it, Modal stops the cloud runs when this process ends. If this process dies, run the same command again: cells already
unpacked are skipped, cells already on the volume are downloaded instead of rerun, only the rest is started. Everything
else (a task, a volume) belongs to the workspace of the active profile (`modal profile list`, `modal profile activate NAME`):
the same command works unchanged on another workspace, which creates its own volume.

Tasks l1 and l2 run the LLM probe (polarity.models.llm.probe), one model per container on an L40S (48 GB: the probe's own check wants 24 GB
free, and a 24 GB card reports less than that). The Hugging Face token comes from a Modal secret named hf-token that holds HF_TOKEN
(`modal secret create hf-token HF_TOKEN=...`); it is only attached to these two tasks, and the model weights are kept on the volume
`polarity-hf-cache` so the full run does not download them again. Each model's predictions are unpacked into results/<release>/llm_smoke
or llm_probe, with a timing_<model>.json next to them; the analysis over all three models is run here afterwards.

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
LIMIT = {"selftest": 900, "bench": 1500, "a2": 7200, "x1": 2700, "x2": 2700,
         "l1": 2400, "l2": 2400, "x4": 2400, "xh": 2700}  # x1: one cell takes about 22 minutes on a T4; A2's slow machine took 43
VOLUME_NAME, VOLUME_PATH = "polarity-results", "/vol"
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)  # per workspace; finished archives wait here until downloaded
KEYED = {"x4": "twotower", "xh": "kge_heads"}  # task -> the results folder its units fill (X4: split|variant; heads: one cell)
LLM_TASKS = {"l1": {"folder": "llm_smoke", "n_pairs": 20}, "l2": {"folder": "llm_probe", "n_pairs": 600}}
HF_CACHE_PATH = "/root/.cache/huggingface"
# the LLM functions need the secret hf-token (and the weights volume) in the workspace; register them only when a run asks for them, so the other tasks work without
WITH_LLM = (not modal.is_local()) or any(a in LLM_TASKS for a in sys.argv)


def x1_folder(preset: str, kind: str = "") -> str:
    """Where the runs of X1 and X2 go under results/<release>/: the notebook's folders for the real run and for the smoke trial
    (the extra-seed baselines have a folder of their own, so the decision gate never sees them)."""
    return "trial_kge" if preset == "smoke" else "neg_sampling_grid_baselines" if kind == "baseline" else "neg_sampling_grid"


def _key_id(key: str) -> str:
    """A unit key as a file name (``cold_drug_tanimoto|decoupled`` has a character a volume path should not)."""
    return key.replace("|", ".")


def volume_folder(task: str, preset: str) -> str:
    return f"{task}{'_smoke' if preset == 'smoke' else ''}/{COMMIT[:10]}"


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
llm_image = image.run_commands("cd /repo && pip install -e '.[kge,llm]'")  # transformers 5.10.1 or later for the Gemma models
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


def _job(task: str, release: str, gpu: str | None, cell: str = "", preset: str = "", batch: int = 16) -> dict:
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
    elif task in ("x1", "x2"):  # one run of the notebook's stage 1 / stage 2 / proposed loops, into the notebook's own folder, so results merge
        from polarity.core import config, paths  # the container has the repository installed
        from polarity.models.kge import units

        u = units.Unit.parse(cell)
        preset = preset or config.section("training")["kge"]["default_preset"]
        folder = f"results/{release}/{x1_folder(preset, u.kind)}"
        _sh("python -m polarity.models.kge.cli " + " ".join(u.cli_args(paths.release_dir(release), "cuda", preset, folder)), log)
        _sh(f"rm -f {folder}/*/grid_results.csv {folder}/*/grid_results_cal.csv", log)  # one run here: the tables are rebuilt from all of them
        archive = _pack(release, x1_folder(preset, u.kind), log)
        dest = Path(VOLUME_PATH) / volume_folder(task, preset)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{u.id}.tar.gz").write_bytes(archive)  # the work is safe on the volume before anything else is read
        VOLUME.commit()
        info["archive_mb"] = round(len(archive) / 1e6, 1)
        try:
            res = json.loads(Path(f"/repo/{folder}/{u.run_dir}/result.json").read_text(encoding="utf-8"))
            out[task] = {"epochs_run": res["epochs_run"], "best_epoch": res["best"]["epoch"], "train_seconds": round(res["seconds"], 1),
                         "val_hits_at_10": res["metrics"]["val"]["hits_at_10"], "val_polarity_auroc": res["metrics"]["val"]["polarity_auroc"]}
        except Exception as e:  # a summary that cannot be read must not cost the run
            out[task] = {"summary_error": repr(e)}
    elif task in KEYED:  # X4: one split and variant of the two-tower, every seed; xh: one cell of the heads ablation
        from polarity.core import config, paths
        from polarity.models.kge import units

        folder = f"results/{release}/{KEYED[task]}"
        if task == "x4":
            _sh("python -m polarity.models.twotower " + " ".join(units.x4_cli_args(cell, paths.release_dir(release), "cuda", folder)), log)
        else:
            preset = preset or config.section("training")["kge"]["default_preset"]
            _sh("python -m polarity.models.kge.cli " + " ".join(units.xh_cli_args(cell, paths.release_dir(release), "cuda", preset, folder)), log)
            _sh(f"rm -f {folder}/heads_results.csv", log)  # one cell here: the table is rebuilt from all of them
        archive = _pack(release, KEYED[task], log)
        dest = Path(VOLUME_PATH) / volume_folder(task, "")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{_key_id(cell)}.tar.gz").write_bytes(archive)  # safe on the volume before anything else is read
        VOLUME.commit()
        info["archive_mb"] = round(len(archive) / 1e6, 1)
    elif task in LLM_TASKS:  # one model of the LLM probe (cell = its key in config/llm.yaml)
        from polarity.core import paths

        folder = f"results/{release}/{LLM_TASKS[task]['folder']}"
        _sh(f"python -m polarity.models.llm.probe check --models {cell}", log)
        run = _sh(f"python -m polarity.models.llm.probe run --bench-dir {paths.release_dir(release)} --split cold_drug_tanimoto --models {cell} "
                  f"--n-pairs {LLM_TASKS[task]['n_pairs']} --batch-size {batch} --out-dir {folder}", log, must=False)
        d = Path("/repo") / folder
        if not (d / "timing.json").exists():  # written after the last regime is scored; without it the run did not finish
            raise RuntimeError(f"the probe run for {cell} did not finish:\n{run[-1500:]}")
        (d / "analysis.json").unlink(missing_ok=True)  # one model's analysis is not the paper's: it is made here once all models are together
        (d / "timing.json").rename(d / f"timing_{cell}.json")
        HF_CACHE.commit()  # the weights stay for the next task
        archive = _pack(release, LLM_TASKS[task]["folder"], log)
        dest = Path(VOLUME_PATH) / volume_folder(task, "")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{cell}.tar.gz").write_bytes(archive)
        VOLUME.commit()
        info["archive_mb"] = round(len(archive) / 1e6, 1)
        out[task] = json.loads((d / f"timing_{cell}.json").read_text(encoding="utf-8"))[cell]
    info |= out | {"steps": log, "container_seconds": round(time.time() - t0, 1)}
    return info


def _register(task: str, gpu: str | None):
    name = f"{task}_{(gpu or 'cpu').lower().replace('-', '_')}"

    def fn(release: str = "1.0", cell: str = "", preset: str = "", batch: int = 16) -> dict:
        return _job(task, release, gpu, cell, preset, batch)

    llm = task in LLM_TASKS
    return app.function(image=llm_image if llm else image, gpu=gpu, cpu=CPU, memory=MEMORY_MIB * (2 if llm else 1), timeout=LIMIT[task], name=name,
                        serialized=False, secrets=[modal.Secret.from_name("hf-token", required_keys=["HF_TOKEN"])] if llm else [],
                        volumes=({VOLUME_PATH: VOLUME} if task in ("x1", "x2") + tuple(KEYED) + tuple(LLM_TASKS) else {})
                        | ({HF_CACHE_PATH: HF_CACHE} if llm else {}))(_named(fn, name))


def _named(fn, name):
    fn.__name__ = fn.__qualname__ = name
    globals()[name] = fn  # Modal finds a function in the container by its module-level name
    return fn


selftest = _register("selftest", None)
BENCH = {g: _register("bench", g) for g in BENCH_GPUS.split(",")}
A2 = {g: _register("a2", g) for g in ("T4", "L4", "A10", "L40S", "A100-40GB")}
X1 = {g: _register("x1", g) for g in ("T4", "L4", "A10")}
X2 = {g: _register("x2", g) for g in ("T4", "L4", "A10")}
UNIT_FUNCTIONS = {"x1": X1, "x2": X2}
KEYED_FUNCTIONS = {t: {"T4": _register(t, "T4")} for t in KEYED}
if WITH_LLM:
    HF_CACHE = modal.Volume.from_name("polarity-hf-cache", create_if_missing=True)
    UNIT_FUNCTIONS |= {t: {"L40S": _register(t, "L40S")} for t in LLM_TASKS}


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


def _unit_keys(task: str, kinds: str, stage1: Path) -> list[str]:
    """The units of X1 or X2, read from the repository here (the code the machines run): one per cell, split and seed."""
    cmd = [_venv_python(), "-m", "polarity.models.kge.units", task, "--kinds", kinds, "--stage1", str(stage1)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit((r.stderr or r.stdout).strip()[-800:])
    return json.loads(r.stdout.strip().splitlines()[-1])["units"]


def _volume_ids(folder: str) -> set[str]:
    try:
        return {Path(e.path).name.removesuffix(".tar.gz") for e in VOLUME.listdir(folder)}
    except Exception:  # the folder does not exist yet: nothing finished before
        return set()


def _patiently(fn, *args, patience: float = 1800.0):
    """``fn(*args)``, but a lost connection on this side (a DNS blip, Wi-Fi) is waited out, up to ``patience`` seconds: the work is in the cloud."""
    t0 = time.time()
    while True:
        try:
            return fn(*args)
        except Exception as e:
            transient = "Connection" in type(e).__name__ or "Timeout" in type(e).__name__ or "getaddrinfo" in str(e) or isinstance(e, OSError)
            if not transient or time.time() - t0 > patience:
                raise
            print(f"  (connection problem, waiting: {type(e).__name__}: {str(e)[:80]})", flush=True)
            time.sleep(20)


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


def _run_units(task: str, release: str, gpu: str, cells: str, kinds: str, shard: str, max_usd: float, out: str, preset: str = "") -> None:
    if gpu not in UNIT_FUNCTIONS[task]:
        raise SystemExit(f"--gpu {gpu}: {task} is set up for {', '.join(UNIT_FUNCTIONS[task])}")
    base = Path("results") / release / x1_folder(preset)
    keys = _unit_keys(task, kinds, base / "stage1")
    units = [dict(zip(("kind", "split", "cell", "seed"), k.split("|")), key=k) for k in keys]
    for u in units:
        u["id"] = f"{u['kind']}.{u['split']}.{u['cell']}.s{u['seed']}"
        stage = "stage2" if u["kind"] == "baseline" else u["kind"]  # a baseline is a stage-2 run in its own folder
        u["dir"] = Path("results") / release / x1_folder(preset, u["kind"]) / (stage if u["split"] == "cold_drug_tanimoto" else f"{stage}_{u['split']}")
        u["result"] = u["dir"] / f"{u['cell']}_s{u['seed']}" / "result.json"
    if cells:
        want = set(cells.split(","))
        unknown = sorted(want - {u["cell"] for u in units})
        if unknown:
            raise SystemExit(f"no such cell {unknown} among the {len(units)} units of {task}")
        units = [u for u in units if u["cell"] in want]
    if shard:  # "0/2": every second unit, starting at 0 (the other workspace takes "1/2")
        i, n = map(int, shard.split("/"))
        units = units[i::n]
    folder = volume_folder(task, preset)
    waiting = _volume_ids(folder)
    have = [u for u in units if u["result"].exists()]
    fetch = [u for u in units if u not in have and u["id"] in waiting]
    run = [u for u in units if u not in have and u["id"] not in waiting]
    worst = len(run) * LIMIT[task] * rate_per_s(gpu)
    print(f"{task} on {gpu}{' (smoke trial, folder ' + x1_folder(preset) + ')' if preset == 'smoke' else ''}: {len(units)} runs; "
          f"{len(have)} already here, {len(fetch)} finished earlier on the volume, {len(run)} to run")
    print(f"  worst case for the {len(run)} to run, if each hits its {LIMIT[task] // 60}-minute limit: ${worst:.2f} (expected about 60% of that or less)")
    if worst > max_usd:
        raise SystemExit(f"worst case ${worst:.2f} is over --max-usd {max_usd}")
    calls = {u["id"]: (u, UNIT_FUNCTIONS[task][gpu].spawn(release, u["key"], preset)) for u in run}  # all at once; Modal queues what the plan cannot run
    failed, billed, unpacked = {}, 0.0, []

    def take(u: dict) -> None:  # download the archive from the volume and unpack it here
        dest = Path(out) / task / f"{u['id']}.tar.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        def download() -> None:
            with dest.open("wb") as fh:
                for chunk in VOLUME.read_file(f"{folder}/{u['id']}.tar.gz"):
                    fh.write(chunk)

        _patiently(download)
        with _Lock(out):
            p = subprocess.run([_venv_python(), "-m", "polarity.results", "unpack", str(dest)], capture_output=True, text=True)
            if p.returncode == 0:
                subprocess.run([_venv_python(), "-m", "polarity.models.kge.cli", "tables", "--out", str(u["dir"])], capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()
        print(f"  unpack {u['id']}: {'ok' if p.returncode == 0 else 'FAILED'}  {tail[-1][:150] if tail else ''}", flush=True)
        if p.returncode == 0:
            unpacked.append(u["id"])

    for u in fetch:
        take(u)
    for uid, (u, call) in calls.items():
        try:
            r = _patiently(call.get)
        except Exception as e:  # one failed run does not stop the others; its archive is simply not there
            failed[uid] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"  FAILED {uid}: {failed[uid]}", flush=True)
            continue
        billed += r["container_seconds"] * rate_per_s(gpu)
        print(f"  finished {uid}: {r['container_seconds'] / 60:.1f} min, about ${r['container_seconds'] * rate_per_s(gpu):.2f}", flush=True)
        take(u)
    print(f"\n{'run':<62}{'epochs':>7}{'best':>6}{'val hits@10':>13}{'val AUROC':>11}{'minutes':>9}")
    for u in units:
        if not u["result"].exists():
            print(f"{u['id']:<62}{'missing':>7}")
            continue
        res = json.loads(u["result"].read_text(encoding="utf-8"))
        v = res["metrics"]["val"]
        print(f"{u['id']:<62}{res['epochs_run']:>7}{res['best']['epoch']:>6}{v['hits_at_10']:>13.3f}{v['polarity_auroc']:>11.3f}{res['seconds'] / 60:>9.1f}")
    print(f"\n{len(unpacked)} of {len(run) + len(fetch)} new runs unpacked; about ${billed:.2f} billed for this call (the dashboard is the authority)")
    if failed or len(unpacked) < len(run) + len(fetch) - len(failed):
        print("to retry the rest, run the same command again: finished runs are not rerun")
        raise SystemExit(1)


def _run_keyed(task: str, release: str, gpu: str, max_usd: float, out: str, cells: str = "") -> None:
    """Tasks x4 and xh: one container per unit (two-tower split and variant, or one heads cell); archives come back through the volume."""
    if gpu not in KEYED_FUNCTIONS[task]:
        raise SystemExit(f"--gpu {gpu}: {task} is set up for {', '.join(KEYED_FUNCTIONS[task])}")
    r = subprocess.run([_venv_python(), "-m", "polarity.models.kge.units", task, *(["--cells", cells] if cells else [])], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit((r.stderr or r.stdout).strip()[-800:])
    info = json.loads(r.stdout.strip().splitlines()[-1])
    keys, dirs = info["units"], info["dirs"]
    base = Path("results") / release / KEYED[task]
    folder = volume_folder(task, "")
    waiting = _volume_ids(folder)
    have = [k for k in keys if all((base / d / "result.json").exists() for d in dirs[k])]
    fetch = [k for k in keys if k not in have and _key_id(k) in waiting]
    run = [k for k in keys if k not in have and _key_id(k) not in waiting]
    worst = len(run) * LIMIT[task] * rate_per_s(gpu)
    print(f"{task} on {gpu}: {len(keys)} units; {len(have)} already here, {len(fetch)} finished earlier on the volume, {len(run)} to run; "
          f"worst case ${worst:.2f} if each hits its {LIMIT[task] // 60}-minute limit")
    if worst > max_usd:
        raise SystemExit(f"worst case ${worst:.2f} is over --max-usd {max_usd}")
    calls = {k: KEYED_FUNCTIONS[task][gpu].spawn(release, k) for k in run}
    failed, billed, unpacked = {}, 0.0, []

    def take(k: str) -> None:
        dest = Path(out) / task / f"{_key_id(k)}.tar.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)

        def download() -> None:
            with dest.open("wb") as fh:
                for chunk in VOLUME.read_file(f"{folder}/{_key_id(k)}.tar.gz"):
                    fh.write(chunk)

        _patiently(download)
        with _Lock(out):
            p = subprocess.run([_venv_python(), "-m", "polarity.results", "unpack", str(dest)], capture_output=True, text=True)
            if p.returncode == 0 and task == "xh":
                subprocess.run([_venv_python(), "-m", "polarity.models.kge.cli", "tables", "--heads", "--out", str(base)], capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()
        print(f"  unpack {k}: {'ok' if p.returncode == 0 else 'FAILED'}  {tail[-1][:150] if tail else ''}", flush=True)
        if p.returncode == 0:
            unpacked.append(k)

    for k in fetch:
        take(k)
    for k, call in calls.items():
        try:
            res = _patiently(call.get)
        except Exception as e:  # one failed unit does not stop the others; rerun the same command to do only what is missing
            failed[k] = f"{type(e).__name__}: {str(e)[-400:]}"
            print(f"  FAILED {k}: {failed[k]}", flush=True)
            continue
        billed += res["container_seconds"] * rate_per_s(gpu)
        print(f"  finished {k}: {res['container_seconds'] / 60:.1f} min, about ${res['container_seconds'] * rate_per_s(gpu):.2f}", flush=True)
        take(k)
    print(f"\n{'run':<46}{'epochs':>7}{'best':>6}{'test hits@10':>14}{'test AUROC':>12}")
    for k in keys:
        for d in dirs[k]:
            f = base / d / "result.json"
            if not f.exists():
                print(f"{d:<46}{'missing':>7}")
                continue
            res = json.loads(f.read_text(encoding="utf-8"))
            t = res["metrics"]["test"] if "metrics" in res else {}
            print(f"{d:<46}{res.get('epochs_run', '-'):>7}{(res.get('best') or {}).get('epoch', '-'):>6}{t.get('hits_at_10', float('nan')):>14.3f}{t.get('polarity_auroc', float('nan')):>12.3f}")
    print(f"\n{len(unpacked)} of {len(run) + len(fetch)} units unpacked; about ${billed:.2f} billed for this call (the dashboard is the authority)")
    if failed or len(unpacked) < len(run) + len(fetch) - len(failed):
        print("to retry the rest, run the same command again: finished units are not rerun")
        raise SystemExit(1)


def _llm_models(wanted: str) -> list[str]:
    """The model keys of config/llm.yaml (read by the project's own Python), or the comma-separated ones asked for."""
    r = subprocess.run([_venv_python(), "-c", "import json; from polarity.core import config; print(json.dumps(list(config.section('llm')['models'])))"],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit((r.stderr or r.stdout).strip()[-800:])
    known = json.loads(r.stdout.strip().splitlines()[-1])
    keys = wanted.split(",") if wanted else known
    if set(keys) - set(known):
        raise SystemExit(f"no such model {sorted(set(keys) - set(known))}; config/llm.yaml has {known}")
    return keys


def _run_llm(task: str, release: str, gpu: str, models: str, max_usd: float, out: str, batch: int) -> None:
    """Tasks l1 and l2: one container per model; each model's predictions come back through the volume and are unpacked here."""
    if gpu not in UNIT_FUNCTIONS[task]:
        raise SystemExit(f"--gpu {gpu}: {task} is set up for {', '.join(UNIT_FUNCTIONS[task])}")
    keys = _llm_models(models)
    base = Path("results") / release / LLM_TASKS[task]["folder"]
    folder = volume_folder(task, "")
    waiting = _volume_ids(folder)
    have = [k for k in keys if (base / f"timing_{k}.json").exists()]
    fetch = [k for k in keys if k not in have and k in waiting]
    run = [k for k in keys if k not in have and k not in waiting]
    worst = len(run) * LIMIT[task] * rate_per_s(gpu)
    print(f"{task} on {gpu}: {len(keys)} models, {LLM_TASKS[task]['n_pairs']} pairs each; {len(have)} already here, {len(fetch)} finished earlier on the volume, "
          f"{len(run)} to run; worst case ${worst:.2f} if each hits its {LIMIT[task] // 60}-minute limit")
    if worst > max_usd:
        raise SystemExit(f"worst case ${worst:.2f} is over --max-usd {max_usd}")
    calls = {k: UNIT_FUNCTIONS[task][gpu].spawn(release, k, "", batch) for k in run}
    failed, billed, unpacked = {}, 0.0, []

    def take(k: str) -> None:
        dest = Path(out) / task / f"{k}.tar.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)

        def download() -> None:
            with dest.open("wb") as fh:
                for chunk in VOLUME.read_file(f"{folder}/{k}.tar.gz"):
                    fh.write(chunk)

        _patiently(download)
        with _Lock(out):
            p = subprocess.run([_venv_python(), "-m", "polarity.results", "unpack", str(dest)], capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()
        print(f"  unpack {k}: {'ok' if p.returncode == 0 else 'FAILED'}  {tail[-1][:150] if tail else ''}", flush=True)
        if p.returncode == 0:
            unpacked.append(k)

    for k in fetch:
        take(k)
    for k, call in calls.items():
        try:
            r = _patiently(call.get)
        except Exception as e:  # one model failing does not stop the others
            failed[k] = f"{type(e).__name__}: {str(e)[-400:]}"
            print(f"  FAILED {k}: {failed[k]}", flush=True)
            continue
        billed += r["container_seconds"] * rate_per_s(gpu)
        print(f"  finished {k}: {r['container_seconds'] / 60:.1f} min, about ${r['container_seconds'] * rate_per_s(gpu):.2f}; {r['gpu_seen']}", flush=True)
        take(k)
    print(f"\n{'model':<16}{'prompts':>9}{'seconds':>9}{'prompts/s':>11}{'unscorable':>12}{'engine':>14}")
    for k in keys:
        f = base / f"timing_{k}.json"
        if not f.exists():
            print(f"{k:<16}{'missing':>9}")
            continue
        t = json.loads(f.read_text(encoding="utf-8"))[k]
        print(f"{k:<16}{t['prompts']:>9}{t['seconds']:>9.0f}{t['prompts_per_s']:>11.1f}{t['unscorable']:>12}{t['engine']:>14}")
    print(f"\n{len(unpacked)} of {len(run) + len(fetch)} models unpacked; about ${billed:.2f} billed for this call (the dashboard is the authority)")
    for k, why in failed.items():
        print(f"  {k}: {why}")
    if failed or len(unpacked) < len(run) + len(fetch) - len(failed):
        raise SystemExit(1)


@app.local_entrypoint()
def main(task: str = "plan", gpus: str = BENCH_GPUS, release: str = "1.0", max_usd: float = 5.0, out: str = "modal_results",
         gpu: str = "T4", cells: str = "", preset: str = "", kinds: str = "proposed,stage2", shard: str = "", models: str = "", batch: int = 16):
    plan = {"selftest": [None], "bench": gpus.split(","), "a2": gpus.split(","), "x1": [gpu] * 26, "x2": [gpu] * 52,
            "l1": ["L40S"] * 3, "l2": ["L40S"] * 3, "x4": [gpu] * 6, "xh": [gpu] * 4}  # the grids' run counts; the launcher reads the real ones
    print(f"commit {COMMIT[:10] or '(none)'} on {BRANCH}; release {release}; container {CPU} cores, {MEMORY_MIB // 1024} GiB")
    for t, g in plan.items():
        print(f"  worst case if every limit is reached, {t:<9} on {','.join(map(str, g)):<32} ${_worst_case(t, g):5.2f}")
    if task == "plan":
        return
    if task in KEYED:
        return _run_keyed(task, release, gpu, max_usd, out, cells)
    if task in LLM_TASKS:
        return _run_llm(task, release, "L40S" if gpu == "T4" else gpu, models, max_usd, out, batch)  # the T4 default of the KGE tasks is too small for these models
    if task in UNIT_FUNCTIONS:
        return _run_units(task, release, gpu, cells, kinds, shard, max_usd, out, preset)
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
