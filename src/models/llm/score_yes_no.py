"""Zero-shot and prompt-based Yes/No log-probability scorer for Qwen3-8B (M2b / M11).

Computes a continuous drug-repurposing score for any (drug_name, disease_name) pair:
    score = log P("Yes") - log P("No")
extracted from the first answer token's log-probability distribution with Qwen3
thinking mode disabled (`think=False` / `enable_thinking=False`).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import requests

from src.config import add_config_arg, get_config, load_config
from src.models.llm.prompts import SYSTEM_PROMPT, YES_NO_QUESTION as ZERO_SHOT_PROMPT_TEMPLATE


@dataclass(frozen=True)
class YesNoScore:
    """Structured result for a single Yes/No log-probability query."""

    drug_name: str
    disease_name: str
    score: float
    log_p_yes: float
    log_p_no: float
    yes_in_top_k: bool
    no_in_top_k: bool
    top_token: str
    latency_ms: float


def format_zero_shot_prompt(drug_name: str, disease_name: str) -> str:
    """Format the canonical M2b zero-shot Yes/No prompt."""
    drug = drug_name.strip()
    disease = disease_name.strip()
    if not drug or not disease:
        raise ValueError("drug_name and disease_name must be non-empty strings.")
    return ZERO_SHOT_PROMPT_TEMPLATE.format(drug_name=drug, disease_name=disease)


def _logsumexp(log_probs: Sequence[float]) -> float:
    """Numerically stable logsumexp over a non-empty sequence of log-probabilities."""
    max_lp = max(log_probs)
    if not math.isfinite(max_lp):
        return max_lp
    return max_lp + math.log(sum(math.exp(lp - max_lp) for lp in log_probs))


def extract_yes_no_logprobs(
    top_token_logprobs: Sequence[Mapping[str, Any]],
) -> tuple[float, float, bool, bool, str]:
    """Aggregate log P(Yes) and log P(No) from top-k candidate token log-probabilities.

    Args:
        top_token_logprobs: Sequence of dicts, each containing `'token'` (`str`)
            and `'logprob'` (`float`) for the first generated answer token.

    Returns:
        Tuple `(log_p_yes, log_p_no, yes_in_top_k, no_in_top_k, top_token)`.
    """
    if not top_token_logprobs:
        raise ValueError("top_token_logprobs is empty; ensure logprobs=True and top_logprobs>=5.")

    yes_lps: list[float] = []
    no_lps: list[float] = []
    all_lps: list[float] = []
    best_token = ""
    best_lp = -math.inf

    for entry in top_token_logprobs:
        tok = str(entry.get("token", ""))
        lp = float(entry["logprob"])
        if not math.isfinite(lp):
            continue
        all_lps.append(lp)
        if lp > best_lp:
            best_lp = lp
            best_token = tok

        norm = tok.strip().strip(".,!?:;\"'").lower()
        if norm == "yes":
            yes_lps.append(lp)
        elif norm == "no":
            no_lps.append(lp)

    if not all_lps:
        raise ValueError("No finite logprob values found in top_token_logprobs.")

    # Upper-bound floor for an unobserved token outside top-k: cannot exceed either
    # the smallest observed top-k logprob or the remaining probability mass.
    min_observed_lp = min(all_lps)
    observed_mass = sum(math.exp(lp) for lp in all_lps if lp <= 0.0)
    rem_mass = max(1.0 - observed_mass, 1e-12)
    fallback_lp = min(min_observed_lp - 1e-6, math.log(rem_mass))

    yes_found = len(yes_lps) > 0
    no_found = len(no_lps) > 0
    log_p_yes = _logsumexp(yes_lps) if yes_found else fallback_lp
    log_p_no = _logsumexp(no_lps) if no_found else fallback_lp

    return log_p_yes, log_p_no, yes_found, no_found, best_token


def _parse_ollama_top_logprobs(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract first-token top_logprobs list from an Ollama /api/chat or /api/generate payload."""
    logprobs = payload.get("logprobs")
    if not isinstance(logprobs, list) or not logprobs:
        raise RuntimeError(
            f"Ollama response missing 'logprobs' list (requires Ollama >= 0.12.11). Keys: {list(payload.keys())}"
        )
    first = logprobs[0]
    top = first.get("top_logprobs")
    if isinstance(top, list) and top:
        return [{"token": item["token"], "logprob": float(item["logprob"])} for item in top]
    if "token" in first and "logprob" in first:
        return [{"token": first["token"], "logprob": float(first["logprob"])}]
    raise RuntimeError(f"Unexpected Ollama logprobs item structure: {first}")


def _parse_openai_top_logprobs(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract first-token top_logprobs list from an OpenAI-compatible /v1/chat/completions payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"OpenAI-compatible response missing 'choices': {payload}")
    lp_obj = choices[0].get("logprobs") or {}
    content = lp_obj.get("content")
    if isinstance(content, list) and content:
        top = content[0].get("top_logprobs") or []
        return [{"token": item["token"], "logprob": float(item["logprob"])} for item in top]
    top_dicts = lp_obj.get("top_logprobs")
    if isinstance(top_dicts, list) and top_dicts and isinstance(top_dicts[0], Mapping):
        return [{"token": k, "logprob": float(v)} for k, v in top_dicts[0].items()]
    raise RuntimeError(f"Unexpected OpenAI-compatible logprobs structure: {lp_obj}")


class LLMBackend(Protocol):
    """Protocol for an inference backend returning first-token top log-probabilities (DIP)."""

    name: str

    def request_top_logprobs(
        self,
        *,
        session: requests.Session,
        base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        top_logprobs: int,
        num_ctx: int,
        timeout_s: float,
    ) -> list[dict[str, Any]]: ...


class OllamaBackend:
    """Ollama `/api/chat` logprob backend with `think=False`."""

    name = "ollama"

    def request_top_logprobs(
        self,
        *,
        session: requests.Session,
        base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        top_logprobs: int,
        num_ctx: int,
        timeout_s: float,
    ) -> list[dict[str, Any]]:
        url = f"{base_url}/api/chat"
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": False,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "options": {
                "num_predict": 1,
                "temperature": 0.0,
                "num_ctx": num_ctx,
                "seed": 42,
            },
        }
        resp = session.post(url, json=body, timeout=timeout_s)
        resp.raise_for_status()
        return _parse_ollama_top_logprobs(resp.json())


class OpenAICompatibleBackend:
    """OpenAI-compatible `/v1/chat/completions` logprob backend."""

    name = "openai"

    def request_top_logprobs(
        self,
        *,
        session: requests.Session,
        base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        top_logprobs: int,
        num_ctx: int,
        timeout_s: float,
    ) -> list[dict[str, Any]]:
        del num_ctx  # Server-managed context window on OpenAI-compatible endpoints
        url = f"{base_url}/v1/chat/completions"
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = session.post(url, json=body, timeout=timeout_s)
        resp.raise_for_status()
        return _parse_openai_top_logprobs(resp.json())


BACKEND_REGISTRY: dict[str, type[LLMBackend]] = {
    "ollama": OllamaBackend,
    "openai": OpenAICompatibleBackend,
}


def resolve_llm_backend(backend: str | LLMBackend) -> LLMBackend:
    """Resolve a backend identifier or pass through a custom `LLMBackend` instance."""
    if not isinstance(backend, str):
        return backend
    cls = BACKEND_REGISTRY.get(backend)
    if cls is None:
        raise ValueError(f"Unsupported backend {backend!r}; expected {tuple(BACKEND_REGISTRY)}.")
    return cls()


class QwenYesNoScorer:
    """Client for scoring (drug, disease) prompts via log P('Yes') - log P('No')."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        backend: str | LLMBackend = "ollama",
        base_url: str = "http://127.0.0.1:11434",
        top_logprobs: int = 20,
        num_ctx: int = 512,
        timeout_s: float = 120.0,
        session: requests.Session | None = None,
    ) -> None:
        self._backend_impl = resolve_llm_backend(backend)
        self.model = model
        self.backend = self._backend_impl.name
        self.base_url = base_url.rstrip("/")
        self.top_logprobs = top_logprobs
        self.num_ctx = num_ctx
        self.timeout_s = timeout_s
        self.session = session or requests.Session()

    def score_prompt(
        self,
        prompt: str,
        drug_name: str = "",
        disease_name: str = "",
    ) -> YesNoScore:
        """Score an arbitrary prompt ending in a Yes/No question."""
        t0 = time.perf_counter()
        top_candidates = self._backend_impl.request_top_logprobs(
            session=self.session,
            base_url=self.base_url,
            model=self.model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            top_logprobs=self.top_logprobs,
            num_ctx=self.num_ctx,
            timeout_s=self.timeout_s,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lp_yes, lp_no, yes_ok, no_ok, top_tok = extract_yes_no_logprobs(top_candidates)
        score = lp_yes - lp_no
        if not math.isfinite(score):
            raise RuntimeError(f"Non-finite score computed for ({drug_name}, {disease_name}): {score}")

        return YesNoScore(
            drug_name=drug_name,
            disease_name=disease_name,
            score=score,
            log_p_yes=lp_yes,
            log_p_no=lp_no,
            yes_in_top_k=yes_ok,
            no_in_top_k=no_ok,
            top_token=top_tok,
            latency_ms=elapsed_ms,
        )

    def score_pair(self, drug_name: str, disease_name: str) -> YesNoScore:
        """Score a zero-shot (drug_name, disease_name) pair using the M2b prompt."""
        prompt = format_zero_shot_prompt(drug_name, disease_name)
        return self.score_prompt(prompt=prompt, drug_name=drug_name, disease_name=disease_name)


def build_dummy_50_pairs() -> list[tuple[str, str]]:
    """Deterministic 50 (drug, disease) pairs for M2b throughput and polarity sanity testing."""
    known_clinical_pairs = [
        # Benefit vs Harm contrast pairs (10 pairs across 5 diseases)
        ("Levodopa", "Parkinson's disease"),
        ("Haloperidol", "Parkinson's disease"),
        ("Metformin", "Type 2 diabetes mellitus"),
        ("Prednisone", "Type 2 diabetes mellitus"),
        ("Lisinopril", "Hypertension"),
        ("Pseudoephedrine", "Hypertension"),
        ("Albuterol", "Asthma"),
        ("Propranolol", "Asthma"),
        ("Lamotrigine", "Epilepsy"),
        ("Bupropion", "Epilepsy"),
    ]
    extra_drugs = [
        "Atorvastatin",
        "Omeprazole",
        "Amoxicillin",
        "Sertraline",
        "Imatinib",
        "Warfarin",
        "Methotrexate",
        "Celecoxib",
        "sumatriptan",
        "Tamoxifen",
    ]
    extra_diseases = [
        "Hypercholesterolemia",
        "Breast cancer",
        "Rheumatoid arthritis",
        "Major depressive disorder",
    ]
    grid_pairs = [(d, dis) for d in extra_drugs for dis in extra_diseases]
    pairs = known_clinical_pairs + grid_pairs
    assert len(pairs) == 50
    return pairs


def query_gpu_memory_mib() -> dict[str, int | None]:
    """Query current NVIDIA GPU memory usage (MiB) via nvidia-smi if available."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        first_line = proc.stdout.strip().splitlines()[0]
        used, total, free = [int(x.strip()) for x in first_line.split(",")[:3]]
        return {"used_mib": used, "total_mib": total, "free_mib": free}
    except Exception:
        return {"used_mib": None, "total_mib": None, "free_mib": None}


def run_benchmark_50(scorer: QwenYesNoScorer, out_json: Path | None = None) -> dict[str, Any]:
    """Run 1 warmup query + 50 M2b dummy pairs and return throughput & VRAM statistics."""
    vram_before = query_gpu_memory_mib()

    t_warm = time.perf_counter()
    warmup = scorer.score_pair("Aspirin", "Headache")
    warmup_s = time.perf_counter() - t_warm
    vram_loaded = query_gpu_memory_mib()

    pairs = build_dummy_50_pairs()
    results: list[YesNoScore] = []
    t_start = time.perf_counter()
    peak_used_mib = vram_loaded["used_mib"] or 0

    for idx, (drug, disease) in enumerate(pairs):
        res = scorer.score_pair(drug, disease)
        results.append(res)
        if idx in (0, 24, 49):
            snap = query_gpu_memory_mib()
            if snap["used_mib"] is not None:
                peak_used_mib = max(peak_used_mib, snap["used_mib"])

    total_s = time.perf_counter() - t_start
    qpm = (len(pairs) / total_s) * 60.0
    est_10k_min = 10_000.0 / qpm
    latencies = sorted(r.latency_ms for r in results)

    summary: dict[str, Any] = {
        "model": scorer.model,
        "backend": scorer.backend,
        "num_ctx": scorer.num_ctx,
        "top_logprobs": scorer.top_logprobs,
        "prompt_template": ZERO_SHOT_PROMPT_TEMPLATE,
        "system_prompt": SYSTEM_PROMPT,
        "n_queries": len(pairs),
        "warmup_load_seconds": round(warmup_s, 3),
        "warmup_score": round(warmup.score, 4),
        "total_wall_seconds_50": round(total_s, 3),
        "queries_per_minute": round(qpm, 2),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
        "median_latency_ms": round(latencies[len(latencies) // 2], 2),
        "est_10000_queries_minutes": round(est_10k_min, 2),
        "est_10000_queries_hours": round(est_10k_min / 60.0, 2),
        "est_2000_probe_minutes": round(2_000.0 / qpm, 2),
        "yes_in_top_k_rate": round(sum(r.yes_in_top_k for r in results) / len(results), 4),
        "no_in_top_k_rate": round(sum(r.no_in_top_k for r in results) / len(results), 4),
        "vram_before_mib": vram_before,
        "vram_loaded_mib": vram_loaded,
        "vram_peak_used_mib": peak_used_mib if peak_used_mib > 0 else None,
        "clinical_contrast_preview": [asdict(r) for r in results[:10]],
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    llm_cfg = get_config().models.llm
    parser = argparse.ArgumentParser(description="Score (drug, disease) pairs with 4-bit Qwen3-8B Yes/No logprobs.")
    add_config_arg(parser)
    parser.add_argument("--drug", type=str, help="Drug name for single-pair scoring.")
    parser.add_argument("--disease", type=str, help="Disease name for single-pair scoring.")
    parser.add_argument("--benchmark-50", action="store_true", help="Run the 50-pair M2b throughput benchmark.")
    parser.add_argument("--model", type=str, default=None, help=f"Model tag/name (default: {llm_cfg.zeroshot_model}).")
    parser.add_argument("--backend", choices=list(BACKEND_REGISTRY), default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON path for benchmark output.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config).models.llm if args.config else llm_cfg
    scorer = QwenYesNoScorer(
        model=args.model or cfg.zeroshot_model,
        backend=args.backend or cfg.backend,
        base_url=args.base_url or cfg.base_url,
        top_logprobs=cfg.top_logprobs,
        num_ctx=args.num_ctx if args.num_ctx is not None else cfg.zeroshot_num_ctx,
        timeout_s=cfg.timeout_s,
    )

    if args.benchmark_50:
        summary = run_benchmark_50(scorer, out_json=args.out_json)
        print(json.dumps(summary, indent=2))
        return 0

    if not args.drug or not args.disease:
        parser.error("Provide either --benchmark-50 or both --drug and --disease.")

    res = scorer.score_pair(args.drug, args.disease)
    print(json.dumps(asdict(res), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
