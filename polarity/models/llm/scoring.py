"""Yes/No logit scoring, backends, the probe runner and its paired analysis (M3.4-M3.5).

Score = ``log P("Yes") - log P("No")`` read from the first generated token's log-probabilities. The
Yes/No *token ids are verified per tokenizer* (``resolve_yes_no_token_ids``) because ``"Yes"`` and
``" Yes"`` are different tokens and some tokenizers split one of them. Thinking is suppressed per
model via the chat template (``suppress_thinking``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np
import polars as pl

from polarity.eval.predictions import write_predictions_jsonl
from polarity.eval import stats
from polarity.models.llm import regimes as R

YES_FORMS = ("Yes", " Yes", "yes", " yes", "YES", " YES")
NO_FORMS = ("No", " No", "no", " no", "NO", " NO")


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


def resolve_yes_no_token_ids(tok: Tokenizer) -> dict[str, dict[str, int]]:
    """Single-token surface forms of Yes / No for ``tok``; raises if either answer has none."""
    out: dict[str, dict[str, int]] = {"yes": {}, "no": {}}
    for key, forms in (("yes", YES_FORMS), ("no", NO_FORMS)):
        for f in forms:
            ids = tok.encode(f, add_special_tokens=False)
            if len(ids) == 1:
                out[key][f] = int(ids[0])
    if not out["yes"] or not out["no"]:
        raise ValueError(f"tokenizer has no single-token form for {'Yes' if not out['yes'] else 'No'}")
    return out


def _lse(xs: Iterable[float]) -> float:
    xs = list(xs)
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def yes_no_score(top_logprobs: Mapping[int, float], ids: Mapping[str, Mapping[str, int]]) -> float | None:
    """``log P(Yes) - log P(No)`` over the verified variants; ``None`` if either side is missing."""
    yes = [top_logprobs[i] for i in ids["yes"].values() if i in top_logprobs]
    no = [top_logprobs[i] for i in ids["no"].values() if i in top_logprobs]
    if not yes or not no:
        return None
    return _lse(yes) - _lse(no)


def suppress_thinking(model_key: str, prompt: str, tokenizer: Any | None = None) -> str:
    """Chat-format ``prompt`` with reasoning turned off for the models that have a thinking mode."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if model_key.startswith(("qwen3", "gemma4", "medgemma")):
            kwargs["enable_thinking"] = False  # Qwen3 inserts an empty <think></think> block; Gemma 4 thinks only when asked
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)
    return prompt


class ScoringBackend(Protocol):
    def score_prompts(self, prompts: Sequence[str]) -> list[float | None]: ...


def run_probe(
    backend: ScoringBackend,
    ctx: R.ProbeContext,
    slice_df: pl.DataFrame,
    *,
    model_tag: str,
    regimes: Sequence[str] = R.REGIMES,
    template: str = "t0",
    split_id: str = "probe",
    out_dir: Path | None = None,
    seed: int = 42,
    skip_existing: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Render every regime's prompts, score them, and (optionally) write M3 prediction JSONLs.

    With ``skip_existing`` a regime whose predictions file is already in ``out_dir`` is read back instead of scored again
    (a regime's file is written only when all of its prompts are scored, so a stopped run never leaves half of one)."""
    result: dict[str, list[dict[str, Any]]] = {}
    for regime in regimes:
        done = Path(out_dir) / model_tag / f"{regime}.jsonl" if out_dir is not None else None
        if skip_existing and done is not None and done.exists():
            result[regime] = [json.loads(line) for line in done.read_text(encoding="utf-8").splitlines() if line]
            continue
        items = R.pairs_to_prompts(ctx, slice_df, regime, template=template, seed=seed)
        leaked = [i for i in items if i["leaks"]]
        if leaked:
            raise AssertionError(f"{len(leaked)} {regime} prompts still contain the drug name, e.g. {leaked[0]['leaks']}")
        scores = backend.score_prompts([i["prompt"] for i in items])
        rows = [
            {"disease_id": i["disease_id"], "drug_id": i["drug_id"], "score": float(s),
             "model_name": f"{model_tag}_{regime}", "split_id": split_id}
            for i, s in zip(items, scores) if s is not None  # an unscorable prompt is omitted, never 0
        ]
        result[regime] = rows
        if out_dir is not None:
            write_predictions_jsonl(rows, Path(out_dir) / model_tag / f"{regime}.jsonl")
    return result


# ----------------------------------------------------------------------------- analysis


def _scores(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r["disease_id"], {})[r["drug_id"]] = float(r["score"])
    return out


def per_disease_pair_accuracy(rows: Iterable[Mapping[str, Any]], slice_df: pl.DataFrame) -> dict[str, float]:
    s = _scores(rows)
    wins: dict[str, list[float]] = {}
    for dis, b, h in slice_df.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows():
        row = s.get(dis, {})
        if b in row and h in row:
            wins.setdefault(dis, []).append(1.0 if row[b] > row[h] else (0.5 if row[b] == row[h] else 0.0))
    return {d: float(np.mean(w)) for d, w in wins.items()}


def analyze_probe(
    predictions: Mapping[str, Mapping[str, list[dict[str, Any]]]],
    slice_df: pl.DataFrame,
    *,
    comparisons: Sequence[tuple[str, str]] = (
        ("signed", "zeroshot"), ("signed", "shuffled"), ("signed", "randomtext"), ("name_masked", "signed"),
        ("name_masked", "zeroshot"),
    ),
    n_boot: int = 2000,
    n_perm: int = 10000,
) -> dict[str, Any]:
    """Per-model/regime matched-pair accuracy with disease-bootstrap CIs and BH-corrected paired tests.

    ``predictions[model][regime] -> rows``. Paired comparisons use only diseases both regimes scored.
    """
    out: dict[str, Any] = {"accuracy": {}, "paired": {}}
    for model, by_regime in predictions.items():
        acc = {r: per_disease_pair_accuracy(rows, slice_df) for r, rows in by_regime.items()}
        out["accuracy"][model] = {
            r: dict(zip(("mean", "lo", "hi"), stats.bootstrap_ci(a, n_boot=n_boot))) | {"n_diseases": len(a)}
            for r, a in acc.items()
        }
        pairs = [(a, b) for a, b in comparisons if a in acc and b in acc]
        if pairs:
            out["paired"][model] = stats.compare_models(acc, pairs, n_boot=n_boot, n_perm=n_perm)
    return out


def load_prediction_dir(path: Path | str) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """``results/llm_probe/<model>/<regime>.jsonl`` -> nested dict (inverse of ``run_probe`` output)."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for f in sorted(Path(path).glob("*/*.jsonl")):
        out.setdefault(f.parent.name, {})[f.stem] = [
            json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line
        ]
    return out
