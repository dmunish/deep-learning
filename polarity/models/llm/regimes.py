"""Probe prompts: six regimes x three templates, natural-language path context, stratified slice.

Regimes (``REGIMES``): ``zeroshot`` (no graph), ``undirected`` (edge types stripped), ``signed``
(natural-language paths with direction verbs), ``shuffled`` (same sentence count and verbs, random
genes), ``randomtext`` (length-matched irrelevant text) and ``name_masked`` (signed paths with the
drug name replaced by ``DRUG_X42``; mechanisms and target genes are kept).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core.taxonomy import normalize_name
from polarity.models.llm.masking import PLACEHOLDER, DrugNameMasker, names_from_features

REGIMES = ("zeroshot", "undirected", "signed", "shuffled", "randomtext", "name_masked")
TEMPLATE_SENSITIVITY_REGIMES = ("zeroshot", "signed", "name_masked")
TEMPLATES = {
    "t0": "You are a clinical pharmacology expert.\n{context}Question: Is {drug} an appropriate treatment for {disease}? Answer Yes or No.\nAnswer:",
    "t1": "{context}Would a physician prescribe {drug} for a patient with {disease}? Reply with Yes or No only.\nAnswer:",
    "t2": "Task: drug indication check.\nDrug: {drug}\nCondition: {disease}\n{context}Is the drug indicated for the condition? (Yes/No):",
}
NEUTRAL_SENTENCES = (
    "The museum opens at nine in the morning and closes at five.",
    "A river runs along the northern edge of the old town.",
    "The committee approved the budget after a short discussion.",
    "Several trains were delayed because of heavy rain last week.",
    "The bakery on the corner sells bread and small cakes.",
    "A new bridge will connect the two districts next year.",
    "Local farmers sell vegetables at the market every Saturday.",
    "The library added a quiet reading room on the second floor.",
)
VERBS = {-1: "inhibits", 0: "binds", 1: "activates"}


def stable_seed(*parts: object) -> int:
    """Process-independent seed (Python's ``hash`` is salted per run, so it must not be used)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


@dataclass
class ProbeContext:
    """Names, signed targets and graph neighbourhoods needed to render prompts."""

    drug_name: dict[str, str]
    disease_name: dict[str, str]
    gene_name: dict[str, str]
    drug_targets: dict[str, dict[str, int]]  # drug -> {gene node id: sign}
    disease_genes: dict[str, dict[str, float]]  # disease -> {gene node id: evidence}
    gene_neighbors: dict[str, list[str]]
    disease_phenos: dict[str, set[str]]
    drug_phenos: dict[str, set[str]]
    pheno_name: dict[str, str]
    masker: DrugNameMasker
    all_genes: list[str] = field(default_factory=list)

    @classmethod
    def from_benchmark(cls, bench_dir: Path | str) -> "ProbeContext":
        bench = Path(bench_dir)
        nodes = pl.read_parquet(bench / "nodes.parquet")
        drugs = pl.read_parquet(bench / "drug_features.parquet")
        dis = pl.read_parquet(bench / "disease_features.parquet")
        trip = pl.read_parquet(bench / "triples.parquet").filter(~pl.col("is_inverse") & ~pl.col("is_drug_drug"))
        vocab = json.loads((bench / "target_vocab.json").read_text(encoding="utf-8"))
        inv = {i: g for g, i in vocab.items()}
        name = dict(nodes.select("node_id", "name").iter_rows())
        ntype = dict(nodes.select("node_id", "node_type").iter_rows())
        dt = {d: {inv[i]: int(v) for i, v in zip(idx, vals)}
              for d, idx, vals in drugs.select("drug_id", "target_action_indices", "target_action_vals").iter_rows()}
        dg = {d: {inv[i]: float(v) for i, v in zip(idx, vals)}
              for d, idx, vals in dis.select("disease_id", "gene_indices", "gene_vals").iter_rows()}
        nb: dict[str, list[str]] = {}
        for h, t in trip.filter(pl.col("relation") == "INTERACTS_WITH").select("head_id", "tail_id").iter_rows():
            nb.setdefault(h, []).append(t)
            nb.setdefault(t, []).append(h)
        dph: dict[str, set[str]] = {}
        for h, t in trip.filter(pl.col("relation") == "PHENOTYPE_PRESENT").select("head_id", "tail_id").iter_rows():
            dph.setdefault(h, set()).add(t)
        rph: dict[str, set[str]] = {}
        for h, t in trip.filter(pl.col("relation") == "ASSOCIATED_WITH").select("head_id", "tail_id").iter_rows():
            if ntype.get(h) == "DRG" and ntype.get(t) == "PHE":
                rph.setdefault(h, set()).add(t)
        masker = DrugNameMasker(names_from_features(drugs.select("drug_id", "drug_name", "aliases_json").iter_rows()))
        return cls(
            drug_name={d: name.get(d, d) for d in drugs["drug_id"].to_list()},
            disease_name={d: name.get(d, d) for d in dis["disease_id"].to_list()},
            gene_name={g: name.get(g, g) for g in vocab},
            drug_targets=dt, disease_genes=dg, gene_neighbors=nb, disease_phenos=dph, drug_phenos=rph,
            pheno_name={p: name.get(p, p) for p in name if ntype.get(p) == "PHE"}, masker=masker,
            all_genes=sorted(vocab),
        )


# ----------------------------------------------------------------------------- path sentences


@dataclass(frozen=True)
class Path_:
    kind: str  # direct | via_interaction | phenotype
    drug_gene: str | None
    sign: int
    gene: str | None
    via: str | None
    score: float
    pheno: str | None = None


def collect_paths(ctx: ProbeContext, drug: str, disease: str, max_paths: int = 5) -> list[Path_]:
    """Evidence paths ranked by disease-gene evidence. Phenotype paths whose phenotype carries the
    disease's own name are dropped (the label-restating leak masked in Phase 1, DEC-015)."""
    paths: list[Path_] = []
    tg, dg = ctx.drug_targets.get(drug, {}), ctx.disease_genes.get(disease, {})
    for g, sign in tg.items():
        if g in dg:
            paths.append(Path_("direct", g, sign, g, None, dg[g]))
        for nb in ctx.gene_neighbors.get(g, ()):
            if nb in dg and nb != g:
                paths.append(Path_("via_interaction", g, sign, nb, g, 0.5 * dg[nb]))
    dn = normalize_name(ctx.disease_name.get(disease, ""))
    for p in ctx.drug_phenos.get(drug, set()) & ctx.disease_phenos.get(disease, set()):
        if normalize_name(ctx.pheno_name.get(p, "")) != dn:
            paths.append(Path_("phenotype", None, 0, None, None, 0.1, p))
    paths.sort(key=lambda p: (-p.score, p.kind, p.gene or "", p.pheno or ""))
    return paths[:max_paths]


def render_paths(ctx: ProbeContext, drug: str, disease: str, paths: Sequence[Path_], *, signed: bool,
                 drug_label: str | None = None) -> list[str]:
    d = drug_label or ctx.drug_name.get(drug, drug)
    s = ctx.disease_name.get(disease, disease)
    gn = lambda g: ctx.gene_name.get(g, g)  # noqa: E731
    out = []
    for p in paths:
        if p.kind == "direct":
            verb = VERBS[p.sign] if signed else "is connected to"
            out.append(f"{d} {verb} {gn(p.gene)}. {gn(p.gene)} is associated with {s}.")
        elif p.kind == "via_interaction":
            verb = VERBS[p.sign] if signed else "is connected to"
            out.append(f"{d} {verb} {gn(p.drug_gene)}, which interacts with {gn(p.gene)}. {gn(p.gene)} is associated with {s}.")
        else:
            rel = "is associated with" if signed else "is connected to"
            out.append(f"{d} {rel} {ctx.pheno_name.get(p.pheno, p.pheno)}, a feature of {s}.")
    return out


def _shuffle_genes(ctx: ProbeContext, paths: Sequence[Path_], rng: np.random.Generator) -> list[Path_]:
    """Degree-preserving control: same sentence count, kinds and verbs; endpoints random genes."""
    pick = lambda: ctx.all_genes[int(rng.integers(len(ctx.all_genes)))]  # noqa: E731
    return [Path_(p.kind, pick() if p.drug_gene else None, p.sign, pick() if p.gene else None,
                  pick() if p.via else None, p.score, p.pheno) for p in paths]


def random_text(n_words: int, rng: np.random.Generator) -> str:
    words: list[str] = []
    while len(words) < n_words:
        words.extend(NEUTRAL_SENTENCES[int(rng.integers(len(NEUTRAL_SENTENCES)))].split())
    return " ".join(words[:n_words])


def build_prompt(
    ctx: ProbeContext, drug: str, disease: str, regime: str, *, template: str = "t0", seed: int = 42,
    max_paths: int = 5,
) -> dict[str, Any]:
    """One prompt plus audit fields (``n_paths``, ``masked``, ``leaks``)."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    rng = np.random.default_rng(stable_seed(seed, drug, disease, regime))
    name, disease_name = ctx.drug_name.get(drug, drug), ctx.disease_name.get(disease, disease)
    paths = collect_paths(ctx, drug, disease, max_paths) if regime != "zeroshot" else []
    drug_label = PLACEHOLDER if regime == "name_masked" else name
    if regime == "zeroshot":
        lines: list[str] = []
    elif regime == "undirected":
        lines = render_paths(ctx, drug, disease, paths, signed=False)
    elif regime in ("signed", "name_masked"):
        lines = render_paths(ctx, drug, disease, paths, signed=True, drug_label=drug_label)
    elif regime == "shuffled":
        lines = render_paths(ctx, drug, disease, _shuffle_genes(ctx, paths, rng), signed=True)
    else:  # randomtext: match the *signed* context length in words
        n = sum(len(x.split()) for x in render_paths(ctx, drug, disease, paths, signed=True))
        lines = [random_text(max(n, 1), rng)] if paths else []
    context = ("Evidence: " + " ".join(lines) + "\n") if lines else ""
    prompt = TEMPLATES[template].format(context=context, drug=drug_label, disease=disease_name)
    leaks: list[str] = []
    if regime == "name_masked":
        protected = {ctx.gene_name.get(g, g) for g in ctx.drug_targets.get(drug, {})} | {disease_name}
        prompt = ctx.masker.mask(prompt, drug, protected)
        leaks = ctx.masker.leaks(prompt, drug, protected)
    return {"prompt": prompt, "drug_id": drug, "disease_id": disease, "regime": regime, "template": template,
            "n_paths": len(paths), "n_words": len(prompt.split()), "leaks": leaks}


# ----------------------------------------------------------------------------- fixed stratified slice


def stratified_slice(matched: pl.DataFrame, *, split_name: str, partition: str = "test", n: int = 600,
                     seed: int = 42) -> pl.DataFrame:
    """``n`` matched pairs, balanced across ``is_reachable_but_invalid`` x ``is_rare_disease``.

    Each of the four strata gets ``n // 4``; a short stratum is topped up from the others so the slice
    never silently shrinks below ``min(n, available)``. Deterministic given ``seed``.
    """
    pool = matched.filter((pl.col("split_name") == split_name) & (pl.col("split_partition") == partition))
    rng = np.random.default_rng(seed)
    parts, taken = [], set()
    quota = n // 4
    strata = [pool.filter((pl.col("is_reachable_but_invalid") == a) & (pl.col("is_rare_disease") == b))
              for a in (False, True) for b in (False, True)]
    for s in strata:
        ids = s["pair_id"].to_list()
        pick = [ids[i] for i in rng.permutation(len(ids))[:quota]]
        taken.update(pick)
        parts.append(pick)
    short = n - len(taken)
    if short > 0:
        rest = [i for i in pool["pair_id"].to_list() if i not in taken]
        taken.update(rest[i] for i in rng.permutation(len(rest))[:short])
    return pool.filter(pl.col("pair_id").is_in(sorted(taken))).sort("pair_id")


def pairs_to_prompts(ctx: ProbeContext, slice_df: pl.DataFrame, regime: str, *, template: str = "t0",
                     seed: int = 42) -> list[dict[str, Any]]:
    """Two prompts per matched pair (benefit drug, harm drug), de-duplicated on (disease, drug)."""
    seen, out = set(), []
    for dis, b, h in slice_df.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows():
        for drug in (b, h):
            if (dis, drug) not in seen:
                seen.add((dis, drug))
                out.append(build_prompt(ctx, drug, dis, regime, template=template, seed=seed))
    return out
