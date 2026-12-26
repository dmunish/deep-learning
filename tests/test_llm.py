"""LLM control probe: masking, regimes, slice, scoring math, runner, budget and analysis (no GPU)."""

from __future__ import annotations

import json
import math

import polars as pl
import pytest

from polarity.models.llm import masking as M
from polarity.models.llm import modal_probe as P
from polarity.models.llm import regimes as R
from polarity.models.llm import scoring as S
from polarity.data.mock import build_mock_benchmark


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("llm_mock")
    build_mock_benchmark(d)
    return d


@pytest.fixture(scope="module")
def ctx(bench):
    return R.ProbeContext.from_benchmark(bench)


@pytest.fixture(scope="module")
def slice_df(bench):
    m = pl.read_parquet(bench / "matched_pairs.parquet")
    return R.stratified_slice(m, split_name="cold_drug_tanimoto", n=40)


# ----------------------------------------------------------------------------- masking


def test_desalted_and_variants():
    assert M.desalted("metformin hydrochloride") == "metformin"
    assert M.desalted("sodium") == "sodium"  # never strips the only word
    v = M.variants(["Metformin Hydrochloride", "Glucophage", "ab"])  # 'ab' too short to mask safely
    assert "Metformin Hydrochloride" in v and "Metformin" in v and "ab" not in v
    assert v[0] == "Metformin Hydrochloride"  # longest first so it is replaced before its prefix


def test_masker_replaces_name_brand_salt_and_code_but_not_protected_strings():
    m = M.DrugNameMasker({"CHEMBL1": ["Metformin Hydrochloride", "Glucophage", "CHEMBL1", "Insulin"]})
    text = "Metformin hydrochloride (Glucophage, CHEMBL1) and metformin inhibit GPD1. Insulin is protected."
    out = m.mask(text, "CHEMBL1", protected={"Insulin"})
    ph = M.PLACEHOLDER
    assert out == f"{ph} ({ph}, {ph}) and {ph} inhibit GPD1. Insulin is protected."
    assert m.leaks(out, "CHEMBL1", protected={"Insulin"}) == []
    assert m.collisions("CHEMBL1", {"insulin"}) == ["Insulin"]


def test_masker_respects_word_boundaries():
    m = M.DrugNameMasker({"D": ["aspirin"]})
    assert m.mask("aspirinogen is not aspirin.", "D") == f"aspirinogen is not {M.PLACEHOLDER}."


# ----------------------------------------------------------------------------- regimes


def _pair(bench):
    m = pl.read_parquet(bench / "matched_pairs.parquet").filter(pl.col("harm_tier") == "contraindication_abs")
    r = m.row(0, named=True)
    return r["benefit_drug_id"], r["harm_drug_id"], r["disease_id"]


def test_every_regime_builds_and_zeroshot_has_no_context(ctx, bench):
    b, _, dis = _pair(bench)
    for regime in R.REGIMES:
        p = R.build_prompt(ctx, b, dis, regime)
        assert ("Evidence:" in p["prompt"]) == (regime != "zeroshot" and p["n_paths"] > 0)
    assert R.build_prompt(ctx, b, dis, "zeroshot")["n_paths"] == 0
    with pytest.raises(ValueError):
        R.build_prompt(ctx, b, dis, "nope")


def test_signed_uses_direction_verbs_undirected_does_not(ctx, bench):
    b, _, dis = _pair(bench)
    signed = R.build_prompt(ctx, b, dis, "signed")["prompt"]
    undirected = R.build_prompt(ctx, b, dis, "undirected")["prompt"]
    assert "inhibits" in signed and "inhibits" not in undirected and "is connected to" in undirected


def test_signed_distinguishes_benefit_from_contraindicated_drug(ctx, bench):
    b, h, dis = _pair(bench)
    assert "inhibits" in R.build_prompt(ctx, b, dis, "signed")["prompt"]
    assert "activates" in R.build_prompt(ctx, h, dis, "signed")["prompt"]


def test_shuffled_keeps_sentence_count_and_verbs_but_changes_genes(ctx, bench):
    b, _, dis = _pair(bench)
    s, sh = R.build_prompt(ctx, b, dis, "signed"), R.build_prompt(ctx, b, dis, "shuffled")
    assert s["n_paths"] == sh["n_paths"] > 0
    assert s["prompt"].count("inhibits") == sh["prompt"].count("inhibits")
    assert s["prompt"] != sh["prompt"]


def test_randomtext_is_length_matched_and_irrelevant(ctx, bench):
    b, _, dis = _pair(bench)
    s, rt = R.build_prompt(ctx, b, dis, "signed"), R.build_prompt(ctx, b, dis, "randomtext")
    assert abs(s["n_words"] - rt["n_words"]) <= 8
    assert "inhibits" not in rt["prompt"]


def test_name_masked_has_no_drug_name_but_keeps_targets(ctx, bench):
    b, _, dis = _pair(bench)
    p = R.build_prompt(ctx, b, dis, "name_masked")
    assert M.PLACEHOLDER in p["prompt"] and p["leaks"] == []
    assert ctx.drug_name[b] not in p["prompt"]
    shared = set(ctx.drug_targets[b]) & set(ctx.disease_genes[dis])
    assert shared and all(ctx.gene_name[g] in p["prompt"] for g in shared)  # mechanism text survives masking


def test_prompt_building_is_deterministic(ctx, bench):
    b, _, dis = _pair(bench)
    a = R.build_prompt(ctx, b, dis, "shuffled", seed=7)["prompt"]
    assert a == R.build_prompt(ctx, b, dis, "shuffled", seed=7)["prompt"]
    assert a != R.build_prompt(ctx, b, dis, "shuffled", seed=8)["prompt"]


def test_stable_seed_is_process_independent():
    assert R.stable_seed(1, "a") == R.stable_seed(1, "a") != R.stable_seed(1, "b")


def test_phenotype_path_with_the_disease_name_is_dropped():
    ctx = R.ProbeContext(
        drug_name={"D": "drugx"}, disease_name={"S": "Headache"}, gene_name={}, drug_targets={}, disease_genes={},
        gene_neighbors={}, disease_phenos={"S": {"P1", "P2"}}, drug_phenos={"D": {"P1", "P2"}},
        pheno_name={"P1": "headache", "P2": "nausea"}, masker=M.DrugNameMasker({"D": ["drugx"]}),
    )
    assert [p.pheno for p in R.collect_paths(ctx, "D", "S")] == ["P2"]


@pytest.mark.parametrize("tpl", list(R.TEMPLATES))
def test_all_templates_render(ctx, bench, tpl):
    b, _, dis = _pair(bench)
    assert ctx.drug_name[b] in R.build_prompt(ctx, b, dis, "signed", template=tpl)["prompt"]


# ----------------------------------------------------------------------------- slice


def test_stratified_slice_deterministic_and_never_short(bench):
    m = pl.read_parquet(bench / "matched_pairs.parquet")
    a = R.stratified_slice(m, split_name="cold_drug_tanimoto", n=40, seed=1)
    assert a.equals(R.stratified_slice(m, split_name="cold_drug_tanimoto", n=40, seed=1))
    avail = m.filter((pl.col("split_name") == "cold_drug_tanimoto") & (pl.col("split_partition") == "test")).height
    assert a.height == min(40, avail)
    big = R.stratified_slice(m, split_name="cold_drug_tanimoto", n=10_000)
    assert big.height == avail and big["pair_id"].n_unique() == big.height


def test_pairs_to_prompts_dedupes_disease_drug(ctx, slice_df):
    items = R.pairs_to_prompts(ctx, slice_df, "zeroshot")
    keys = [(i["disease_id"], i["drug_id"]) for i in items]
    assert len(keys) == len(set(keys)) and len(items) <= 2 * slice_df.height


# ----------------------------------------------------------------------------- scoring


class FakeTok:
    vocab = {"Yes": 1, " Yes": 2, "yes": 3, "No": 4, " No": 5, "no": 6}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[text]] if text in self.vocab else [101, 102]  # unknown forms split in two


def test_resolve_yes_no_token_ids_keeps_single_token_forms_only():
    ids = S.resolve_yes_no_token_ids(FakeTok())
    assert ids["yes"] == {"Yes": 1, " Yes": 2, "yes": 3} and ids["no"] == {"No": 4, " No": 5, "no": 6}

    class Bad(FakeTok):
        def encode(self, text, add_special_tokens=False):
            return [9, 9] if text.strip().lower() == "yes" else super().encode(text)

    with pytest.raises(ValueError):
        S.resolve_yes_no_token_ids(Bad())


def test_yes_no_score_is_logsumexp_difference():
    ids = {"yes": {"Yes": 1, " Yes": 2}, "no": {"No": 4}}
    lp = {1: math.log(0.3), 2: math.log(0.2), 4: math.log(0.1)}
    assert S.yes_no_score(lp, ids) == pytest.approx(math.log(0.5) - math.log(0.1))
    assert S.yes_no_score({1: -1.0}, ids) is None  # no 'No' mass among the top-k -> unscorable, not 0


def test_suppress_thinking_passes_enable_thinking_false_for_the_models_that_have_a_thinking_mode():
    class T:
        def apply_chat_template(self, msgs, **kw):
            return f"<chat think={kw.get('enable_thinking')}>{msgs[0]['content']}"

    assert S.suppress_thinking("qwen3_8b", "q", T()) == "<chat think=False>q"
    assert S.suppress_thinking("gemma4_e4b", "q", T()) == "<chat think=False>q"
    assert S.suppress_thinking("medgemma2_e4b", "q", T()) == "<chat think=False>q"
    assert S.suppress_thinking("some_other_model", "q", T()) == "<chat think=None>q"
    assert S.suppress_thinking("x", "q") == "q"


# ----------------------------------------------------------------------------- runner and analysis


class KeywordBackend:
    """A deterministic fake LLM: likes 'inhibits', dislikes 'activates', ignores everything else."""

    def score_prompts(self, prompts):
        return [(1.0 if "inhibits" in p else 0.0) - (1.0 if "activates" in p else 0.0) for p in prompts]


def test_run_probe_writes_valid_m3_predictions_for_all_regimes(ctx, slice_df, tmp_path):
    from polarity.eval.predictions import validate_file

    res = S.run_probe(KeywordBackend(), ctx, slice_df, model_tag="fake", out_dir=tmp_path)
    assert set(res) == set(R.REGIMES)
    for regime in R.REGIMES:
        f = tmp_path / "fake" / f"{regime}.jsonl"
        assert validate_file(f)[0] == []
        assert json.loads(f.read_text().splitlines()[0])["model_name"] == f"fake_{regime}"


def test_run_probe_omits_unscorable_prompts():
    class Some:
        def score_prompts(self, prompts):
            return [None if i % 2 else 1.0 for i, _ in enumerate(prompts)]

    c = R.ProbeContext(drug_name={"A": "alpha", "B": "beta"}, disease_name={"S": "s"}, gene_name={}, drug_targets={},
                       disease_genes={}, gene_neighbors={}, disease_phenos={}, drug_phenos={}, pheno_name={},
                       masker=M.DrugNameMasker({"A": ["alpha"], "B": ["beta"]}))
    sl = pl.DataFrame({"disease_id": ["S"], "benefit_drug_id": ["A"], "harm_drug_id": ["B"]})
    assert len(S.run_probe(Some(), c, sl, model_tag="m", regimes=("zeroshot",))["zeroshot"]) == 1


def test_run_probe_fails_loudly_if_a_masked_prompt_leaks(ctx, slice_df, monkeypatch):
    real = R.build_prompt

    def leaky(ctx_, drug, disease, regime, **kw):
        out = real(ctx_, drug, disease, regime, **kw)
        if regime == "name_masked":
            out["leaks"] = ["oops"]
        return out

    monkeypatch.setattr(R, "build_prompt", leaky)
    with pytest.raises(AssertionError, match="still contain the drug name"):
        S.run_probe(KeywordBackend(), ctx, slice_df, model_tag="x", regimes=("name_masked",))


def test_analyze_probe_detects_sign_reading_model(ctx, slice_df):
    preds = {"fake": S.run_probe(KeywordBackend(), ctx, slice_df, model_tag="fake")}
    rep = S.analyze_probe(preds, slice_df, n_boot=300, n_perm=500)
    acc = rep["accuracy"]["fake"]
    assert acc["signed"]["mean"] > acc["zeroshot"]["mean"] and acc["zeroshot"]["mean"] <= 0.55
    paired = {(r["a"], r["b"]): r for r in rep["paired"]["fake"]}
    assert paired[("signed", "zeroshot")]["diff"] > 0 and "p_bh" in paired[("signed", "zeroshot")]


def test_load_prediction_dir_roundtrip(ctx, slice_df, tmp_path):
    S.run_probe(KeywordBackend(), ctx, slice_df, model_tag="fake", out_dir=tmp_path, regimes=("zeroshot", "signed"))
    assert set(S.load_prediction_dir(tmp_path)["fake"]) == {"zeroshot", "signed"}


# ----------------------------------------------------------------------------- budget / preflight


def test_prompt_count_formula():
    assert P.prompt_count(600) == 2 * 600 * (6 + 2 * 3) == 14400


def test_plan_budget_flags_over_cap_and_scales_with_pairs():
    ok = P.plan_budget(200, ["qwen3_8b"])
    assert ok["within_budget"] and ok["per_model"]["qwen3_8b"]["prompts"] == P.prompt_count(200)
    big = P.plan_budget(100_000, list(P.MODELS))
    assert not big["within_budget"] and big["total_usd"] > big["cap_usd"]
    assert P.plan_budget(800, list(P.MODELS))["total_usd"] > P.plan_budget(400, list(P.MODELS))["total_usd"]


def test_dry_run_reports_without_gpu(bench, tmp_path):
    out = P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), dry_run=True)
    assert out["plan"]["within_budget"] and out["prompts_one_template"] > 0 and (tmp_path / "slice.parquet").exists()


def test_run_all_end_to_end_with_fake_backend(bench, tmp_path):
    rep = P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path),
                    backend_factory=lambda m: KeywordBackend())
    assert (tmp_path / "analysis.json").exists() and "qwen3_8b" in rep["accuracy"]
    assert {f.stem for f in (tmp_path / "qwen3_8b_t1").glob("*.jsonl")} == set(R.TEMPLATE_SENSITIVITY_REGIMES)


def test_over_budget_run_refuses_to_launch(bench, tmp_path):
    with pytest.raises(SystemExit):
        P.run_all(str(bench), "cold_drug_tanimoto", list(P.MODELS), 100_000, str(tmp_path))


def test_module_imports_without_modal_installed():
    assert P.MODELS["qwen3_8b"].hf_id.startswith("Qwen/") and P.MODELS["medgemma2_e4b"].gated and not P.MODELS["gemma4_e4b"].gated
