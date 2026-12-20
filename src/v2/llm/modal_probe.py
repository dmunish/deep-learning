"""Modal vLLM scoring script for the multi-model LLM control probe (M3.4 / M3.5).  **GPU task.**

Run (after the Day-1 pre-flight below succeeds):

    modal run -m src.v2.llm.modal_probe run --bench-dir /data/benchmark_v2 --split cold_drug_tanimoto \\
        --models qwen3_8b,second_8b,large_27b --n-pairs 600 --out-dir /data/llm_probe

Day-1 pre-flight (no GPU, run locally):  ``python -m src.v2.llm.modal_probe preflight``
  * confirms Hugging Face access to every gated model in ``MODELS`` (TxGemma needs accepted terms),
  * prints the estimated Modal spend against the cap.

The module imports cleanly without ``modal`` / ``vllm`` installed; those are only touched inside the
remote functions. Prices in ``GPU_USD_PER_HOUR`` and throughputs in ``DEFAULT_THROUGHPUT`` are
placeholders: **verify against modal.com/pricing and replace the throughput with the value measured by
the first ``--dry-run``/smoke call before the full launch.**
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.v2.llm import regimes as R
from src.v2.llm import scoring as S


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    gpu: str
    dtype: str  # bf16 | fp8
    gated: bool = False
    note: str = ""


MODELS: dict[str, ModelSpec] = {
    "qwen3_8b": ModelSpec("qwen3_8b", "Qwen/Qwen3-8B", "L4", "bf16"),
    "second_8b": ModelSpec("second_8b", "meta-llama/Llama-3.1-8B-Instruct", "A10G", "bf16", gated=True,
                           note="swap for a biomedical 7-9B model if preferred"),
    "large_27b": ModelSpec("large_27b", "google/txgemma-27b-chat", "A100-80GB", "bf16", gated=True,
                           note="TxGemma terms must be accepted on the HF account first; alt: Qwen/Qwen3-32B fp8 on L40S"),
}
# USD per GPU-hour. PLACEHOLDERS - verify on modal.com/pricing.
GPU_USD_PER_HOUR = {"L4": 0.80, "A10G": 1.10, "L40S": 1.95, "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95}
# prompts / second with prefix caching and short prompts: conservative guesses, replace by measurement.
DEFAULT_THROUGHPUT = {"L4": 25.0, "A10G": 30.0, "L40S": 60.0, "A100-40GB": 80.0, "A100-80GB": 70.0, "H100": 150.0}
BUDGET_CAP_USD = 10.0


def prompt_count(n_pairs: int, n_regimes: int = 6, n_templates_extra: int = 2, n_sensitivity_regimes: int = 3) -> int:
    """Prompts per model: 2 per pair per regime, plus two extra templates on the sensitivity regimes."""
    return 2 * n_pairs * (n_regimes + n_templates_extra * n_sensitivity_regimes)


def plan_budget(
    n_pairs: int, models: Sequence[str], *, throughput: dict[str, float] | None = None,
    prices: dict[str, float] | None = None, overhead_min: float = 6.0,
) -> dict[str, Any]:
    """Estimated Modal cost per model (+ model-load overhead) and total, against ``BUDGET_CAP_USD``."""
    thr, price = throughput or DEFAULT_THROUGHPUT, prices or GPU_USD_PER_HOUR
    n = prompt_count(n_pairs)
    per = {}
    for m in models:
        spec = MODELS[m]
        hours = (n / thr[spec.gpu] + overhead_min * 60) / 3600
        per[m] = {"gpu": spec.gpu, "prompts": n, "hours": round(hours, 3), "usd": round(hours * price[spec.gpu], 2)}
    total = round(sum(v["usd"] for v in per.values()), 2)
    return {"per_model": per, "total_usd": total, "cap_usd": BUDGET_CAP_USD, "within_budget": total <= BUDGET_CAP_USD}


def check_hf_access(hf_id: str, token: str | None = None) -> dict[str, Any]:
    """Whether the (possibly gated) repo's config is downloadable with the current HF token."""
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(hf_id, "config.json", token=token)
        return {"model": hf_id, "ok": True}
    except Exception as exc:  # noqa: BLE001 - report any failure to the user, do not guess
        return {"model": hf_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


# ----------------------------------------------------------------------------- remote scoring

try:  # pragma: no cover - requires the modal package
    import modal

    app = modal.App("cure-or-cause-llm-probe")
    _image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "vllm", "huggingface_hub", "polars", "numpy"  # pin versions after the Day-1 smoke test
    )
    _vol = modal.Volume.from_name("cure-or-cause-data", create_if_missing=True)

    def _make(gpu: str, timeout: int):
        @app.function(image=_image, gpu=gpu, volumes={"/data": _vol}, timeout=timeout,
                      secrets=[modal.Secret.from_name("huggingface")], name=f"score_{gpu.lower().replace('-', '_')}")
        def fn(model_key: str, prompts: list[str]) -> list[float | None]:
            return _score_with_vllm(model_key, prompts)

        return fn

    _REMOTE = {"L4": _make("L4", 3600), "A10G": _make("A10G", 3600), "A100-80GB": _make("A100-80GB", 7200)}
except Exception:  # noqa: BLE001
    modal = None  # type: ignore[assignment]
    app = None
    _REMOTE = {}


def _score_with_vllm(model_key: str, prompts: list[str]) -> list[float | None]:  # pragma: no cover - GPU
    """Runs *inside* the Modal container: one-token generation with prefix caching, top-20 logprobs."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = MODELS[model_key]
    llm = LLM(spec.hf_id, dtype="bfloat16" if spec.dtype == "bf16" else "auto",
              quantization="fp8" if spec.dtype == "fp8" else None, enable_prefix_caching=True,
              max_model_len=4096, gpu_memory_utilization=0.90)
    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    ids = S.resolve_yes_no_token_ids(tok)
    chat = [S.suppress_thinking(model_key, p, tok) for p in prompts]
    outs = llm.generate(chat, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
    scores: list[float | None] = []
    for o in outs:
        lp = {tid: v.logprob for tid, v in (o.outputs[0].logprobs[0] or {}).items()}
        scores.append(S.yes_no_score(lp, ids))
    return scores


class ModalBackend:  # pragma: no cover - GPU
    def __init__(self, model_key: str, batch: int = 512) -> None:
        self.key, self.batch = model_key, batch

    def score_prompts(self, prompts: Sequence[str]) -> list[float | None]:
        fn = _REMOTE[MODELS[self.key].gpu]
        out: list[float | None] = []
        for s in range(0, len(prompts), self.batch):
            out.extend(fn.remote(self.key, list(prompts[s : s + self.batch])))
        return out


def run_all(bench_dir: str, split: str, models: Sequence[str], n_pairs: int, out_dir: str, *,
            dry_run: bool = False, backend_factory=None) -> dict[str, Any]:
    """Score the fixed slice with each model and every regime; template sensitivity on 3 regimes."""
    import polars as pl

    plan = plan_budget(n_pairs, models)
    if not plan["within_budget"] and not dry_run:
        raise SystemExit(f"estimated ${plan['total_usd']} exceeds the ${plan['cap_usd']} cap; lower --n-pairs or --models")
    ctx = R.ProbeContext.from_benchmark(bench_dir)
    matched = pl.read_parquet(Path(bench_dir) / "matched_pairs.parquet")
    slice_df = R.stratified_slice(matched, split_name=split, n=n_pairs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    slice_df.write_parquet(out / "slice.parquet")
    if dry_run:
        n = sum(len(R.pairs_to_prompts(ctx, slice_df, r)) for r in R.REGIMES)
        return {"plan": plan, "n_pairs": slice_df.height, "prompts_one_template": n}
    preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for m in models:
        backend = (backend_factory or ModalBackend)(m)
        preds[m] = S.run_probe(backend, ctx, slice_df, model_tag=m, out_dir=out)
        for tpl in ("t1", "t2"):  # template sensitivity: only zeroshot / signed / name_masked
            S.run_probe(backend, ctx, slice_df, model_tag=f"{m}_{tpl}", regimes=R.TEMPLATE_SENSITIVITY_REGIMES,
                        template=tpl, out_dir=out)
    report = S.analyze_probe(preds, slice_df)
    (out / "analysis.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["preflight", "plan", "run", "analyze"])
    ap.add_argument("--bench-dir", default="data/benchmark_v2")
    ap.add_argument("--split", default="cold_drug_tanimoto")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--n-pairs", type=int, default=600)
    ap.add_argument("--out-dir", default="results/llm_probe")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    models = a.models.split(",")
    if a.cmd == "plan":
        print(json.dumps(plan_budget(a.n_pairs, models), indent=1))
    elif a.cmd == "preflight":
        print(json.dumps({"plan": plan_budget(a.n_pairs, models),
                          "hf_access": [check_hf_access(MODELS[m].hf_id) for m in models]}, indent=1))
    elif a.cmd == "run":
        print(json.dumps(run_all(a.bench_dir, a.split, models, a.n_pairs, a.out_dir, dry_run=a.dry_run),
                         indent=1, default=float))
    else:
        import polars as pl

        sl = pl.read_parquet(Path(a.out_dir) / "slice.parquet")
        print(json.dumps(S.analyze_probe(S.load_prediction_dir(a.out_dir), sl), indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
