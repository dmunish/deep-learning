"""D9: the label-text check. No network: openFDA is replaced by a fake that answers from a dictionary."""

from __future__ import annotations

import json
import re
import urllib.parse

import polars as pl
import pytest

from polarity.data import fda_label_check as F
from polarity.data import label_audit as LA


def rec(set_id, when, subs, text, *, product="HUMAN PRESCRIPTION DRUG", boxed="", warn=""):
    return {"set_id": set_id, "effective_time": when, "openfda": {"substance_name": subs, "product_type": [product]},
            "contraindications": [text], "boxed_warning": [boxed] if boxed else [], "warnings": [warn] if warn else []}


class FakeFDA:
    """``answers``: drug term (lower case) -> results; a term that is not there is a 404."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, url):
        term = re.search(r'substance_name:"([^"]+)"', urllib.parse.unquote(url)).group(1).lower()
        self.calls.append(term)
        return {"results": self.answers[term]} if term in self.answers else None


def _nodes():
    drugs = {"D1": "ALPHA HYDROCHLORIDE", "D2": "BETA", "D3": "GAMMA", "D4": "DELTA", "D5": "CHEMBL999"}
    dis = {"X1": ("type 2 diabetes mellitus", ["t2dm"], ["adult-onset diabetes"]), "X2": ("liver disease", [], []),
           "X3": ("asthma", [], []), "X4": ("infection", [], []), "X5": ("diabetes mellitus", [], []),
           "X6": ("glaucoma", [], []), "X7": ("migraine", [], []), "X8": ("gout", [], []),
           **{f"X{i}": (f"disease number {i}", [], []) for i in range(9, 15)}}
    rows = [(k, "DRG", json.dumps({"name": v})) for k, v in drugs.items()]
    rows += [(k, "DIS", json.dumps({"name": n, "exact_synonyms": e, "related_synonyms": r})) for k, (n, e, r) in dis.items()]
    return pl.DataFrame(rows, schema=["id", "label", "properties"], orient="row")


def _edges():
    return pl.DataFrame([{"from": "X5", "to": "X1", "label": "DIS-DIS", "relation": "PARENT", "properties": "{}"}])


def _phrases():
    return F.DiseasePhrases(_nodes(), LA.disease_neighbours(_edges()))


ALPHA = [rec("a1", "20250101", ["ALPHA HYDROCHLORIDE"], "Contraindicated in patients with liver disease.", warn="Use caution in asthma."),
         rec("a2", "20240101", ["ALPHA", "OTHER"], "combination: severe glaucoma"),
         rec("a3", "20260101", ["ALPHA"], "otc label: migraine", product="HUMAN OTC DRUG"),
         *[rec(f"old{i}", f"2020010{i}", ["ALPHA"], f"Older label {i}. Gout.") for i in range(1, 8)]]


# ----------------------------------------------------------------------------- text and phrases


def test_normalisation_is_the_same_for_phrases_and_text():
    assert F.normalize("Diabetes  Mellitus,") == F.normalize("diabetes mellitus") == "diabete mellitu"
    assert F.normalize("Kidneys; glass; 5 mg/mL") == "kidney glass 5 mg ml"
    assert F.normalize("Type-2") == "type 2"


def test_only_specific_phrases_are_used():
    assert not F.usable(F.normalize("infection")) and not F.usable(F.normalize("Disease")) and not F.usable("tb")
    assert F.usable(F.normalize("bacterial infection")) and F.usable("t2dm") and F.usable(F.normalize("liver disease"))


def test_a_phrase_matches_whole_words_in_order():
    text = F.normalize("Not for patients with severe liver disease, or delivery complications.")
    assert F.contains(text, F.normalize("liver disease")) and not F.contains(text, "liver complication")
    assert not F.contains(text, "liver disease severe") and not F.contains(F.normalize("delivery"), "liver")


def test_strict_phrases_are_name_and_exact_synonyms_lenient_adds_related_and_one_step():
    strict, lenient = _phrases().phrases("X1")
    assert strict == {"type 2 diabete mellitu", "t2dm"}
    assert {"adult onset diabete", F.normalize("diabetes mellitus")} <= lenient and strict <= lenient
    assert _phrases().phrases("X4") == (set(), set())  # "infection" alone is generic: nothing left to match


# ----------------------------------------------------------------------------- labels


def test_labels_are_prescription_single_substance_newest_five():
    kept = F.select_labels("ALPHA HYDROCHLORIDE", ALPHA)
    assert [k["set_id"] for k in kept] == ["a1", "old7", "old6", "old5", "old4"]  # no combination, no OTC, newest first, five
    assert kept[0]["sections"]["contraindications"].startswith("Contraindicated") and set(kept[0]["sections"]) == set(F.LENIENT_SECTIONS)
    assert F.select_labels("ALPHA", [rec("x", "2025", ["BETA"], "t")]) == []


def test_fetch_is_cached_and_a_missing_drug_is_recorded_as_none(tmp_path):
    fake = FakeFDA({"alpha": ALPHA})
    first = F.fetch_drug("ALPHA HYDROCHLORIDE", tmp_path, fake, pause=0)
    second = F.fetch_drug("ALPHA HYDROCHLORIDE", tmp_path, fake, pause=0)
    assert fake.calls == ["alpha"] and first == second and first["n_returned"] == len(ALPHA) and len(first["labels"]) == 5
    nolabel = F.fetch_drug("GAMMA", tmp_path, fake, pause=0)
    assert nolabel["labels"] == [] and F.fetch_drug("GAMMA", tmp_path, fake, pause=0) == nolabel and fake.calls == ["alpha", "gamma"]
    assert F.fetch_drug("CHEMBL999", tmp_path, fake, pause=0)["labels"] == [] and fake.calls == ["alpha", "gamma"]  # a code is never looked up
    with pytest.raises(FileNotFoundError, match="offline"):
        F.fetch_drug("BETA", tmp_path, fake, offline=True)


# ----------------------------------------------------------------------------- statuses


def _text(contra="", boxed="", warn="", wc=""):
    return {"contraindications": F.normalize(contra), "boxed_warning": F.normalize(boxed), "warnings": F.normalize(warn),
            "warnings_and_cautions": F.normalize(wc)}


def test_status_strict_lenient_only_not_stated_and_no_label():
    ph = _phrases()
    t = _text(contra="Contraindicated in liver disease and in type 2 diabetes mellitus.", warn="asthma attacks; adult-onset diabetes")
    assert F.check(t, *ph.phrases("X2"))["status"] == "stated_strict"
    assert F.check(t, *ph.phrases("X1")) == {"status": "stated_strict", "section": "contraindications", "phrase": "t2dm"} or \
        F.check(t, *ph.phrases("X1"))["status"] == "stated_strict"
    assert F.check(t, *ph.phrases("X3")) == {"status": "stated_lenient_only", "section": "warnings", "phrase": "asthma"}  # only in Warnings
    parent_only = _text(contra="Do not use in diabetes mellitus.")
    assert F.check(parent_only, *ph.phrases("X1")) == {"status": "stated_lenient_only", "section": "contraindications", "phrase": "diabete mellitu"}
    assert F.check(t, *ph.phrases("X6"))["status"] == "not_stated" and F.check(t, *ph.phrases("X4"))["status"] == "not_stated"
    assert F.check(None, *ph.phrases("X2")) == {"status": "no_us_label", "section": "", "phrase": ""}


def test_a_strict_phrase_in_a_warning_section_only_is_not_strict():
    ph = _phrases()
    assert F.check(_text(boxed="liver disease"), *ph.phrases("X2"))["status"] == "stated_lenient_only"


def test_rates_leave_out_pairs_without_a_label_and_carry_intervals():
    rows = [{"status": s} for s in ["stated_strict"] * 2 + ["stated_lenient_only"] + ["not_stated"] * 5 + ["no_us_label"] * 4]
    r = F.rates(rows)
    assert r["pairs"] == 12 and r["counts"]["no_us_label"] == 4
    assert (r["strict"]["k"], r["strict"]["n"], r["lenient"]["k"]) == (2, 8, 3) and r["strict"]["ci95"][0] < 0.25 < r["strict"]["ci95"][1]
    assert F.rates([{"status": "no_us_label"}])["strict"]["rate"] is None


# ----------------------------------------------------------------------------- sampling


def _labels():
    rows = [(f"D{d}", f"X{x}", "contraindication_abs") for d in (1, 2) for x in (1, 2, 3, 4, 6)]
    rows += [(f"D{d}", f"X{x}", "contraindication_rel") for d in (1, 2) for x in (7, 8)] + [("D1", "X5", "indication")]
    rows += [("D3", f"X{x}", "contraindication_abs") for x in range(9, 15)]  # the only abs pairs on X9..X14: candidate controls for D1 and D2
    return pl.DataFrame(rows, schema=["drug_id", "disease_id", "tier"], orient="row").with_columns(pl.lit("S").alias("source"))


def test_sample_is_seeded_grouped_and_never_repeats_a_pair():
    conf = pl.DataFrame({"drug_id": ["D1"], "disease_id": ["X1"]})
    a, b = F.sample_pairs(_labels(), conf, n_abs=4, n_rel=3), F.sample_pairs(_labels(), conf, n_abs=4, n_rel=3)
    assert a.equals(b) and a.group_by("group").len().sort("group").rows() == [("conflict", 1), ("contraindication_abs", 4), ("contraindication_rel", 3)]
    assert a.select("drug_id", "disease_id").is_duplicated().sum() == 0
    assert a.filter(pl.col("group") == "contraindication_abs").join(conf, on=["drug_id", "disease_id"]).height == 0  # claimed by 'conflict'
    assert F.sample_pairs(_labels(), conf, n_abs=100, n_rel=100).height == 1 + 15 + 4  # small pools are taken whole
    assert not F.sample_pairs(_labels(), conf, n_abs=4, n_rel=3, seed=7).equals(a)


def test_controls_are_three_new_diseases_per_pair_for_the_same_drug():
    lab = _labels()
    sample = F.sample_pairs(lab, pl.DataFrame({"drug_id": ["D1"], "disease_id": ["X1"]}), n_abs=3, n_rel=2)
    ctrl = F.sample_controls(sample, lab)
    assert ctrl.height == 3 * sample.height and ctrl.equals(F.sample_controls(sample, lab))
    known = {(d, x) for d, x in lab.select("drug_id", "disease_id").iter_rows()}
    assert not any((d, x) in known for _, d, x in ctrl.iter_rows())  # a disease the release pairs with the drug is never a control
    for (_, d, _), grp in zip(sample.iter_rows(), range(sample.height)):
        chunk = ctrl.slice(grp * 3, 3)
        assert set(chunk["drug_id"]) == {d} and chunk["disease_id"].n_unique() == 3


# ----------------------------------------------------------------------------- the whole run


def _bench(tmp_path):
    bench, sub, out = tmp_path / "bench", tmp_path / "sub", tmp_path / "out"
    for d in (bench, sub, out):
        d.mkdir()
    _labels().write_parquet(bench / "labels_safety.parquet")
    _nodes().write_parquet(sub / "nodes.parquet")
    _edges().write_parquet(sub / "edges.parquet")
    pl.DataFrame({"drug_id": ["D1"], "disease_id": ["X1"]}).write_csv(out / "sidekick_conflicts.csv")
    return bench, sub, out


def test_run_writes_rates_controls_labels_and_the_rule_hash(tmp_path):
    bench, sub, out = _bench(tmp_path)
    fake = FakeFDA({"alpha": ALPHA, "beta": [rec("b1", "20250101", ["BETA"], "Contraindicated in asthma and gout.")]})
    res = F.run(bench, sub, out, tmp_path / "cache", fetch=fake, pause=0, n_abs=100, n_rel=100)
    assert res["matching_rule_sha256"] == LA.rule_sha256() and res["sample"] == {"conflict": 1, "contraindication_abs": 15, "contraindication_rel": 4}
    assert res["drugs"]["looked_up"] == 3 and res["drugs"]["with_label"] == 2 and sorted(fake.calls) == ["alpha", "beta", "gamma"]
    assert res["drugs"]["no_us_label"] == ["GAMMA"] and res["drugs"]["without_label"] == 1 and res["pairs"]["all"]["counts"]["no_us_label"] == 6
    assert res["pairs"]["all"]["pairs"] == 20 and res["controls"]["all"]["pairs"] == 60
    assert [l["set_id"] for l in res["labels_used"]["ALPHA HYDROCHLORIDE"]][0] == "a1"
    table = pl.read_csv(out / "fda_label_check_pairs.csv")
    assert set(table["kind"]) == {"pair", "control"} and set(table["status"]) <= set(F.STATUSES) and table.height == 20 + 60
    liver = table.filter((pl.col("drug_id") == "D1") & (pl.col("disease_id") == "X2") & (pl.col("kind") == "pair"))
    assert liver["status"].to_list() == ["stated_strict"]
    again = F.run(bench, sub, out, tmp_path / "cache", fetch=lambda url: pytest.fail("fetched twice"), offline=True, n_abs=100, n_rel=100)
    assert again["pairs"] == res["pairs"] and again["controls"] == res["controls"]


def test_run_needs_the_d6_output_first(tmp_path):
    bench, sub, out = _bench(tmp_path)
    (out / "sidekick_conflicts.csv").unlink()
    with pytest.raises(FileNotFoundError, match="label_audit"):
        F.run(bench, sub, out, tmp_path / "cache", fetch=FakeFDA({}), pause=0)


# ----------------------------------------------------------------------------- the doc and the code say the same


def test_the_written_rule_and_the_code_agree():
    doc = (LA.RULE_DOC).read_text(encoding="utf-8")
    sec = " ".join(doc[doc.index("## Second check: the drug's current US label"):doc.index("## Files")].split())  # (line breaks do not matter)
    assert f"(seed {F.SEED})" in sec and f"{F.N_ABS} pairs" in sec and f"{F.N_REL} pairs" in sec
    assert "five newest" in sec and F.KEEP_LABELS == 5 and "three **control** pairs" in sec and F.N_CONTROLS == 3
    assert f"at least {'four'} characters" in sec and F.MIN_PHRASE_CHARS == 4
    generic = re.search(r"generic words: ([^.]+)\.", sec).group(1)
    assert set(w.strip() for w in generic.split(",")) == set(F.GENERIC_WORDS)
    for s in F.LENIENT_SECTIONS:
        assert f"`{s}`" in sec
    assert F.PRODUCT_TYPE in sec and "api.fda.gov/drug/label.json" in sec and F.API.endswith("drug/label.json")
    for status in F.STATUSES:
        assert f"`{status}`" in sec
    assert [g for g in F.GROUPS if f"`{g}`" in sec] == list(F.GROUPS)


def test_controls_never_loop_when_a_drug_has_no_candidate_left():
    lab = pl.DataFrame([("D1", "X1", "contraindication_abs"), ("D1", "X2", "contraindication_abs"), ("D2", "X3", "contraindication_abs")],
                       schema=["drug_id", "disease_id", "tier"], orient="row")
    sample = pl.DataFrame([("contraindication_abs", "D1", "X1"), ("contraindication_abs", "D2", "X3")], schema=["group", "drug_id", "disease_id"], orient="row")
    ctrl = F.sample_controls(sample, lab, k=3)
    assert ctrl.filter(pl.col("drug_id") == "D1").height == 1 and ctrl.filter(pl.col("drug_id") == "D2").height == 2  # as many as exist


class _Resp:
    def __init__(self, body):
        self._b = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, *a):
        return self._b


def test_the_client_retries_a_cut_off_download_and_a_dropped_connection_but_not_a_missing_drug(monkeypatch):
    import http.client
    import io
    import urllib.error

    calls = []
    script = [http.client.IncompleteRead(b"par", 10), urllib.error.URLError("Name or service not known"), _Resp(b'{"results": [1]}')]

    def fake_open(req, timeout=0):
        calls.append(1)
        step = script[len(calls) - 1]
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(F.urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    assert F.http_get("https://x") == {"results": [1]} and len(calls) == 3
    monkeypatch.setattr(F.urllib.request, "urlopen", lambda req, timeout=0: (_ for _ in ()).throw(urllib.error.HTTPError("u", 404, "nf", {}, io.BytesIO())))
    assert F.http_get("https://x") is None  # openFDA answers 404 for "no match": that is a drug without a label, not an error
    monkeypatch.setattr(F.urllib.request, "urlopen", lambda req, timeout=0: (_ for _ in ()).throw(http.client.IncompleteRead(b"", 1)))
    with pytest.raises(http.client.IncompleteRead):
        F.http_get("https://x", retries=3)  # gives up after the last try rather than hiding the failure


def test_the_label_cache_is_not_locked_as_an_input():
    import fnmatch

    from polarity.core import config

    skip = config.section("sources")["lock_exclude"]
    assert any(fnmatch.fnmatch("external/raw/openfda/metformin.json.gz", pat) for pat in skip)
    assert not any(fnmatch.fnmatch("external/sidekick.csv", pat) for pat in skip)  # real inputs stay locked
