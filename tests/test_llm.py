"""LLM control probe: masking, regimes, slice, scoring math, the probe script and analysis (no GPU, no model downloads)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl
import pytest

from polarity.models.llm import masking as M
from polarity.models.llm import probe as P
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


# ----------------------------------------------------------------------------- planning and the environment check


def test_prompt_count_formula():
    assert P.prompt_count(600) == 2 * 600 * (6 + 2 * 3) == 14400


def test_plan_hours_scale_with_pairs_and_speed():
    a, b = P.plan_hours(400, ["qwen3_8b"]), P.plan_hours(800, ["qwen3_8b"])
    assert a["per_model"]["qwen3_8b"]["prompts"] == P.prompt_count(400) and b["total_hours"] > a["total_hours"]
    fast = P.plan_hours(600, ["qwen3_8b"], throughput={"qwen3_8b": 100.0})
    assert fast["total_hours"] < P.plan_hours(600, ["qwen3_8b"], throughput={"qwen3_8b": 10.0})["total_hours"]
    both = P.plan_hours(600, list(P.MODELS))
    assert both["total_hours"] == pytest.approx(sum(v["hours"] for v in both["per_model"].values()), abs=0.01)


def test_config_names_every_model_with_what_it_needs_and_no_platform():
    assert P.MODELS["qwen3_8b"].hf_id.startswith("Qwen/") and P.MODELS["medgemma2_e4b"].gated and not P.MODELS["gemma4_e4b"].gated
    assert set(P.DEFAULT_THROUGHPUT) == set(P.MODELS) and all(m.min_vram_gb > 0 for m in P.MODELS.values())
    assert P._version(P.MODELS["gemma4_e4b"].min_transformers) > P._version("5.9.0")  # numeric, so 5.10.1 is later than 5.9.0
    text = (P.config.ROOT / "config" / "llm.yaml").read_text(encoding="utf-8").lower() + Path(P.__file__).read_text(encoding="utf-8").lower()
    import re

    assert not re.search(r"\bmodal\b|\busd\b", text)  # (whole words: "multimodal" is fine)


def test_environment_check_names_each_problem_and_the_gated_model_hint(monkeypatch):
    seen = []
    rows = P.check_environment(["qwen3_8b", "medgemma2_e4b"], access=lambda hf: seen.append(hf) or {"ok": hf.startswith("Qwen"), "detail": hf})
    by = {r["check"]: r for r in rows}
    assert seen == [P.MODELS["qwen3_8b"].hf_id, P.MODELS["medgemma2_e4b"].hf_id]
    assert by["access qwen3_8b"]["ok"] and not by["access medgemma2_e4b"]["ok"] and "accept its terms" in by["access medgemma2_e4b"]["detail"]
    assert {"gpu", "transformers"} <= set(by) and all(set(r) == {"check", "ok", "detail"} for r in rows)
    monkeypatch.setattr(P.importlib.util, "find_spec", lambda name: None)
    assert not {r["check"]: r for r in P.check_environment(["qwen3_8b"], engine="vllm", access=lambda hf: {"ok": True, "detail": ""})}["vllm"]["ok"]


def test_check_command_exit_status(monkeypatch, capsys):
    monkeypatch.setattr(P, "check_environment", lambda models, engine="transformers": [{"check": "gpu", "ok": True, "detail": "x"}])
    assert P.main(["check"]) == 0 and "probe check ok" in capsys.readouterr().out
    monkeypatch.setattr(P, "check_environment", lambda models, engine="transformers": [{"check": "gpu", "ok": False, "detail": "none"}])
    assert P.main(["check"]) == 1 and "FAIL" in capsys.readouterr().out


def test_engine_choice_is_validated(monkeypatch):
    monkeypatch.setattr(P.importlib.util, "find_spec", lambda name: None)
    assert P.resolve_engine("transformers") == "transformers"
    with pytest.raises(SystemExit, match="vllm"):
        P.resolve_engine("vllm")
    with pytest.raises(SystemExit, match="must be one of"):
        P.resolve_engine("tensorrt")


# ----------------------------------------------------------------------------- the transformers backend, with a fake model


class _Enc(dict):
    def to(self, device):
        return self


class _FakeTok:
    """One token per word; pads on whichever side ``padding_side`` says (the backend must set it to the left)."""

    pad_token, eos_token, padding_side = None, "<eos>", "right"
    VOCAB = {"Yes": [1], "No": [2]}

    def encode(self, text, add_special_tokens=False):
        return self.VOCAB.get(text, [3, 4])  # every other surface form is two tokens, so it is not used

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        import torch

        rows = [[7] * len(t.split()) for t in texts]
        width = max(map(len, rows))
        ids, mask = [], []
        for r in rows:
            pad = [0] * (width - len(r))
            ids.append(pad + r if self.padding_side == "left" else r + pad)
            mask.append([0] * len(pad) + [1] * len(r) if self.padding_side == "left" else [1] * len(r) + [0] * len(pad))
        return _Enc(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class _FakeModel:
    """The score it gives a prompt is its length in words, so any mix-up of order or padding changes the answer."""

    def __init__(self):
        self.batches = []

    def __call__(self, input_ids, attention_mask):
        import torch
        from types import SimpleNamespace

        assert bool(attention_mask[:, -1].all()), "the last position must be a real token in every row (left padding)"
        self.batches.append(input_ids.shape[0])
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 8)
        logits[:, -1, 1] = attention_mask.sum(dim=1).float()  # logit of "Yes"
        return SimpleNamespace(logits=logits)


def _fake_backend(batch_size=2):
    m = _FakeModel()
    return P.TransformersBackend("qwen3_8b", batch_size=batch_size, device="cpu", model=m, tokenizer=_FakeTok()), m


def test_backend_scores_come_back_in_input_order_whatever_the_batching():
    be, model = _fake_backend(batch_size=2)
    prompts = ["a b c", "a", "a b c d e f", "a b", "a b c d"]
    scores = be.score_prompts(prompts)
    assert scores == pytest.approx([3, 1, 6, 2, 4]) and model.batches == [2, 2, 1]  # score = words: log P(Yes) - log P(No)
    assert be.tok.padding_side == "left" and be.tok.pad_token == "<eos>"
    s = be.summary()
    assert s["prompts"] == 5 and s["unscorable"] == 0 and s["seconds"] >= 0


def test_backend_refuses_to_truncate_a_long_prompt_silently(monkeypatch):
    be, _ = _fake_backend()
    monkeypatch.setattr(P, "MAX_PROMPT_TOKENS", 3)
    with pytest.raises(ValueError, match="limit"):
        be.score_prompts(["a b c d", "a"])


# ----------------------------------------------------------------------------- the run


def test_dry_run_reports_without_a_model(bench, tmp_path):
    out = P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), dry_run=True)
    assert out["plan"]["total_hours"] > 0 and out["prompts_one_template"] > 0 and (tmp_path / "slice.parquet").exists()


def test_run_all_end_to_end_with_fake_backend(bench, tmp_path):
    rep = P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), backend_factory=lambda m: KeywordBackend())
    assert (tmp_path / "analysis.json").exists() and "qwen3_8b" in rep["accuracy"]
    assert {f.stem for f in (tmp_path / "qwen3_8b_t1").glob("*.jsonl")} == set(R.TEMPLATE_SENSITIVITY_REGIMES)


def test_run_all_records_the_measured_speed(bench, tmp_path):
    P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), backend_factory=lambda m: _fake_backend(8)[0])
    t = json.loads((tmp_path / P.TIMING_FILE).read_text(encoding="utf-8"))["qwen3_8b"]
    assert t["engine"] == "transformers" and t["prompts"] == P.prompt_count(20) and t["unscorable"] == 0 and "gpu" in t


def test_a_stopped_run_resumes_without_scoring_finished_regimes_again(bench, tmp_path):
    first = KeywordBackend()
    calls = []
    first.score_prompts = lambda prompts, _f=KeywordBackend.score_prompts: calls.append(len(prompts)) or _f(first, prompts)
    P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), backend_factory=lambda m: first)
    assert calls  # the first run scored everything

    class Forbidden:
        def score_prompts(self, prompts):
            raise AssertionError("a finished regime was scored again")

    before = {f.name: f.read_bytes() for f in (tmp_path / "qwen3_8b").glob("*.jsonl")}
    rep = P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), backend_factory=lambda m: Forbidden())
    assert before == {f.name: f.read_bytes() for f in (tmp_path / "qwen3_8b").glob("*.jsonl")} and "qwen3_8b" in rep["accuracy"]
    (tmp_path / "qwen3_8b" / "signed.jsonl").unlink()  # a regime that did not finish is scored again, and only that one
    seen = []

    class Counting(KeywordBackend):
        def score_prompts(self, prompts):
            seen.append(len(prompts))
            return super().score_prompts(prompts)

    P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), backend_factory=lambda m: Counting())
    assert len(seen) == 1 and (tmp_path / "qwen3_8b" / "signed.jsonl").exists()


def test_a_folder_holding_a_different_slice_is_refused(bench, tmp_path):
    P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 20, str(tmp_path), backend_factory=lambda m: KeywordBackend())
    with pytest.raises(SystemExit, match="different slice"):
        P.run_all(str(bench), "cold_drug_tanimoto", ["qwen3_8b"], 10, str(tmp_path), backend_factory=lambda m: KeywordBackend())


def test_unknown_model_is_refused_before_anything_is_written(bench, tmp_path):
    with pytest.raises(SystemExit, match="unknown model"):
        P.run_all(str(bench), "cold_drug_tanimoto", ["nope"], 20, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
