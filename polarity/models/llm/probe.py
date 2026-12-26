"""Score the LLM control probe on this machine's GPU (task E11; smoke test L1, full run L2).  **GPU task.**

    python -m polarity.models.llm.probe check                      # GPU, libraries, Hugging Face access: stops at the first problem
    python -m polarity.models.llm.probe plan --n-pairs 600         # prompts and hours per model, from config/llm.yaml
    python -m polarity.models.llm.probe run --models qwen3_8b      # score one model; finished regimes are skipped on a rerun
    python -m polarity.models.llm.probe analyze                    # accuracy with intervals and paired tests, over everything scored

Each model is asked, for every pair, whether the drug treats the disease, in six prompt regimes plus a name-masked control;
the score is ``log P(Yes) - log P(No)`` read from the next-token probabilities (``scoring.py``). Nothing is generated.

Engines. ``transformers`` (default) runs one forward pass per batch and reads the exact probabilities of the Yes and No
tokens from the whole vocabulary; it works on any single GPU. ``vllm`` (optional, Linux only, ``pip install vllm`` in its
own environment) is faster through prefix caching but only returns the 20 most likely tokens, so a prompt where Yes or No
is not among them is left out and counted in ``timing.json``. Use one engine for all three models in a paper table.
Run one model per command: a long-lived process that loads several large models in turn keeps memory it should have freed.

Out of memory: lower ``--batch-size``. Measured speed of each run is written to ``timing.json`` next to the predictions;
task L1 copies it into ``config/llm.yaml``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from polarity.core import config, paths, provenance
from polarity.models.llm import regimes as R
from polarity.models.llm import scoring as S

ENGINES = ("transformers", "vllm")
MAX_PROMPT_TOKENS = 4096
TIMING_FILE = "timing.json"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    dtype: str  # only bf16 is supported
    min_vram_gb: float
    min_transformers: str
    gated: bool = False
    note: str = ""


_LLM = config.section("llm")
MODELS: dict[str, ModelSpec] = {
    k: ModelSpec(k, v["hf_id"], v.get("dtype", "bf16"), float(v["min_vram_gb"]), str(v["min_transformers"]),
                 gated=bool(v.get("gated", False)), note=v.get("note", ""))
    for k, v in _LLM["models"].items()
}
DEFAULT_THROUGHPUT = dict(_LLM["throughput_prompts_per_s"])  # per model; placeholders until L1 measures them
LOAD_OVERHEAD_MIN = float(_LLM.get("load_overhead_min", 6.0))


# ----------------------------------------------------------------------------- planning


def prompt_count(n_pairs: int, n_regimes: int = 6, n_templates_extra: int = 2, n_sensitivity_regimes: int = 3) -> int:
    """Prompts per model: 2 per pair per regime, plus two extra templates on the sensitivity regimes."""
    return 2 * n_pairs * (n_regimes + n_templates_extra * n_sensitivity_regimes)


def plan_hours(n_pairs: int, models: Sequence[str], *, throughput: dict[str, float] | None = None,
               load_overhead_min: float = LOAD_OVERHEAD_MIN) -> dict[str, Any]:
    """GPU hours per model (scoring at the stated speed plus loading the weights) and in total."""
    thr = throughput or DEFAULT_THROUGHPUT
    n = prompt_count(n_pairs)
    per = {m: {"prompts": n, "prompts_per_s": thr[m], "hours": round((n / thr[m] + load_overhead_min * 60) / 3600, 3)}
           for m in models}
    return {"per_model": per, "total_hours": round(sum(v["hours"] for v in per.values()), 3)}


# ----------------------------------------------------------------------------- environment check


def _version(text: str) -> tuple[int, ...]:
    parts = []
    for p in text.split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_hf_access(hf_id: str, token: str | None = None) -> dict[str, Any]:
    """Whether the (possibly gated) repo's config is downloadable with the current Hugging Face login."""
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(hf_id, "config.json", token=token)
        return {"ok": True, "detail": f"{hf_id} is reachable"}
    except Exception as exc:  # noqa: BLE001 - report any failure, do not guess
        return {"ok": False, "detail": f"{hf_id}: {type(exc).__name__}: {str(exc)[:160]}"}


def check_environment(models: Sequence[str], *, engine: str = "transformers", access: Callable[[str], dict[str, Any]] = check_hf_access,
                      ) -> list[dict[str, Any]]:
    """One row per thing the run needs: ``{"check", "ok", "detail"}``. Nothing is downloaded except each model's config."""
    rows: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        rows.append({"check": name, "ok": bool(ok), "detail": detail})

    need_gb = max(MODELS[m].min_vram_gb for m in models)
    try:
        import torch

        if not torch.cuda.is_available():
            add("gpu", False, "no GPU is visible to torch (install the CUDA build of torch on this machine)")
        else:
            p = torch.cuda.get_device_properties(0)
            gb = p.total_memory / 2**30
            add("gpu", gb >= need_gb, f"{p.name}, {gb:.0f} GB" + ("" if gb >= need_gb else f"; these models need about {need_gb:.0f} GB"))
    except ImportError:
        add("gpu", False, "torch is not installed")
    try:
        import transformers

        have, need = _version(transformers.__version__), max(_version(MODELS[m].min_transformers) for m in models)
        add("transformers", have >= need, f"{transformers.__version__}" + ("" if have >= need else f"; these models need {'.'.join(map(str, need))} or later"))
    except ImportError:
        add("transformers", False, "not installed: pip install -e \".[llm]\"")
    if engine == "vllm":
        add("vllm", importlib.util.find_spec("vllm") is not None, "installed" if importlib.util.find_spec("vllm") else "not installed (Linux only); use --engine transformers")
    for m in models:
        r = access(MODELS[m].hf_id)
        hint = " (gated: accept its terms on the model page, then `huggingface-cli login` or set HF_TOKEN)" if MODELS[m].gated and not r["ok"] else ""
        add(f"access {m}", r["ok"], r["detail"] + hint)
    return rows


# ----------------------------------------------------------------------------- scoring backends


def resolve_engine(engine: str) -> str:
    if engine not in ENGINES:
        raise SystemExit(f"--engine must be one of {ENGINES}, got {engine!r}")
    if engine == "vllm" and importlib.util.find_spec("vllm") is None:
        raise SystemExit("--engine vllm needs the vllm package (Linux only; pip install vllm in its own environment); "
                         "use --engine transformers instead")
    return engine


class _Timed:
    """Counts what a backend scored, how long it took and how many prompts it could not score."""

    def __init__(self) -> None:
        self.prompts = self.unscorable = 0
        self.seconds = 0.0

    def summary(self) -> dict[str, Any]:
        return {"prompts": self.prompts, "seconds": round(self.seconds, 2), "unscorable": self.unscorable,
                "prompts_per_s": round(self.prompts / self.seconds, 2) if self.seconds else None}


class TransformersBackend(_Timed):
    """Left-padded batches through the model; Yes/No probabilities from the last position over the whole vocabulary."""

    engine = "transformers"

    def __init__(self, model_key: str, *, batch_size: int = 16, device: str = "cuda", model: Any = None, tokenizer: Any = None) -> None:
        super().__init__()
        self.key, self.batch_size, self.device = model_key, batch_size, device
        if model is None:  # pragma: no cover - needs weights
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            spec = MODELS[model_key]
            tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
            try:
                model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=torch.bfloat16)
            except (ValueError, KeyError):  # a multimodal checkpoint that the text-only class does not accept
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(spec.hf_id, dtype=torch.bfloat16)
            model = model.to(device).eval()
        self.model, self.tok = model, tokenizer
        self.tok.padding_side = "left"  # the last position is then the real last token of every row
        if getattr(self.tok, "pad_token", None) is None:
            self.tok.pad_token = self.tok.eos_token
        self.ids = S.resolve_yes_no_token_ids(self.tok)
        self.token_ids = sorted({i for forms in self.ids.values() for i in forms.values()})

    def score_prompts(self, prompts: Sequence[str]) -> list[float | None]:
        import torch

        texts = [S.suppress_thinking(self.key, p, self.tok) for p in prompts]
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # longest first: similar lengths batch together, and a
        out: list[float | None] = [None] * len(texts)  # memory problem shows up at once instead of at the end
        t0 = time.perf_counter()
        with torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s : s + self.batch_size]
                enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
                if enc["input_ids"].shape[1] > MAX_PROMPT_TOKENS:
                    raise ValueError(f"a prompt has {enc['input_ids'].shape[1]} tokens, over the {MAX_PROMPT_TOKENS} limit; do not truncate it silently")
                enc = enc.to(self.device)
                logits = self.model(**enc).logits[:, -1, :]
                picked = torch.log_softmax(logits.float(), dim=-1)[:, self.token_ids].cpu().tolist()
                for row, i in enumerate(idx):
                    out[i] = S.yes_no_score(dict(zip(self.token_ids, picked[row])), self.ids)
        self.seconds += time.perf_counter() - t0
        self.prompts += len(texts)
        self.unscorable += sum(v is None for v in out)
        return out


class VllmBackend(_Timed):  # pragma: no cover - needs vllm and a GPU; checked by task L1
    """One-token generation with prefix caching; Yes/No from the 20 most likely tokens."""

    engine = "vllm"

    def __init__(self, model_key: str, **_: Any) -> None:
        super().__init__()
        from transformers import AutoTokenizer
        from vllm import LLM

        spec = MODELS[model_key]
        self.key, self.tok = model_key, AutoTokenizer.from_pretrained(spec.hf_id)
        self.llm = LLM(spec.hf_id, dtype="bfloat16", enable_prefix_caching=True, max_model_len=MAX_PROMPT_TOKENS, gpu_memory_utilization=0.90)
        self.ids = S.resolve_yes_no_token_ids(self.tok)

    def score_prompts(self, prompts: Sequence[str]) -> list[float | None]:
        from vllm import SamplingParams

        texts = [S.suppress_thinking(self.key, p, self.tok) for p in prompts]
        tokens = [{"prompt_token_ids": self.tok(t, add_special_tokens=False)["input_ids"]} for t in texts]  # same tokens as the other engine
        t0 = time.perf_counter()
        outs = self.llm.generate(tokens, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
        self.seconds += time.perf_counter() - t0
        scores = [S.yes_no_score({tid: v.logprob for tid, v in (o.outputs[0].logprobs[0] or {}).items()}, self.ids) for o in outs]
        self.prompts += len(scores)
        self.unscorable += sum(v is None for v in scores)
        return scores


def make_backend(model_key: str, engine: str = "transformers", *, batch_size: int = 16, device: str = "cuda") -> Any:
    engine = resolve_engine(engine)
    return VllmBackend(model_key) if engine == "vllm" else TransformersBackend(model_key, batch_size=batch_size, device=device)


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def _record_timing(out: Path, model: str, backend: Any, **extra: Any) -> None:
    if not hasattr(backend, "summary"):
        return
    path = out / TIMING_FILE
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[model] = {"engine": getattr(backend, "engine", "?"), "gpu": _gpu_name(), **backend.summary(), **extra}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- the run


def run_all(bench_dir: str, split: str, models: Sequence[str], n_pairs: int, out_dir: str, *, dry_run: bool = False,
            backend_factory: Callable[[str], Any] | None = None, engine: str = "transformers", batch_size: int = 16,
            device: str = "cuda") -> dict[str, Any]:
    """Score the fixed slice with each model and every regime (template sensitivity on three regimes).

    Rerunning into the same folder skips every regime that already has its predictions, so a stopped run resumes. A folder
    holding a different slice (other split, size or release build) is refused."""
    import polars as pl

    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m!r}; config/llm.yaml has: {', '.join(MODELS)}")
    plan = plan_hours(n_pairs, models)
    ctx = R.ProbeContext.from_benchmark(bench_dir)
    matched = pl.read_parquet(Path(bench_dir) / "matched_pairs.parquet")
    slice_df = R.stratified_slice(matched, split_name=split, n=n_pairs)
    out = Path(out_dir)
    if (out / "slice.parquet").exists() and not pl.read_parquet(out / "slice.parquet").equals(slice_df):
        raise SystemExit(f"{out} already holds predictions for a different slice (split, size or release); use another --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    provenance.stamp(out, bench_dir, command="polarity.models.llm.probe run", split=split, models=list(models), n_pairs=n_pairs, dry_run=dry_run)
    slice_df.write_parquet(out / "slice.parquet")
    if dry_run:
        n = sum(len(R.pairs_to_prompts(ctx, slice_df, r)) for r in R.REGIMES)
        return {"plan": plan, "n_pairs": slice_df.height, "prompts_one_template": n}
    for m in models:
        backend = backend_factory(m) if backend_factory else make_backend(m, engine, batch_size=batch_size, device=device)
        S.run_probe(backend, ctx, slice_df, model_tag=m, out_dir=out, skip_existing=True)
        for tpl in ("t1", "t2"):  # template sensitivity: only zeroshot / signed / name_masked
            S.run_probe(backend, ctx, slice_df, model_tag=f"{m}_{tpl}", regimes=R.TEMPLATE_SENSITIVITY_REGIMES, template=tpl,
                        out_dir=out, skip_existing=True)
        _record_timing(out, m, backend, batch_size=batch_size)
        del backend
    return analyze_folder(out)


def analyze_folder(out: Path | str) -> dict[str, Any]:
    """Accuracy and paired tests over every model folder under ``out``; also written to ``analysis.json``."""
    import polars as pl

    out = Path(out)
    report = S.analyze_probe(S.load_prediction_dir(out), pl.read_parquet(out / "slice.parquet"))
    (out / "analysis.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


# ----------------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "plan", "run", "analyze"])
    ap.add_argument("--bench-dir", default=str(paths.release_dir()))
    ap.add_argument("--split", default="cold_drug_tanimoto")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="keys in config/llm.yaml (default: all)")
    ap.add_argument("--n-pairs", type=int, default=600)
    ap.add_argument("--out-dir", default=str(paths.results_dir() / "llm_probe"))
    ap.add_argument("--engine", default="transformers", choices=ENGINES)
    ap.add_argument("--batch-size", type=int, default=16, help="prompts per forward pass (transformers engine); lower it on out of memory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="render the prompts and report the plan without loading a model")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    models = list(a.models)
    if a.cmd == "plan":
        print(json.dumps(plan_hours(a.n_pairs, models), indent=1))
    elif a.cmd == "check":
        rows = check_environment(models, engine=a.engine)
        for r in rows:
            print(f"{'ok  ' if r['ok'] else 'FAIL'}  {r['check']:<22} {r['detail']}")
        bad = [r for r in rows if not r["ok"]]
        print("probe check ok" if not bad else f"{len(bad)} problem(s): fix them before running")
        return 1 if bad else 0
    elif a.cmd == "run":
        print(json.dumps(run_all(a.bench_dir, a.split, models, a.n_pairs, a.out_dir, dry_run=a.dry_run, engine=a.engine,
                                 batch_size=a.batch_size, device=a.device), indent=1, default=float))
    else:
        print(json.dumps(analyze_folder(a.out_dir), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
