"""Paper numbers come from result files; the lint refuses a number typed into the paper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polarity import paper_numbers as P

REPO = Path(__file__).resolve().parents[1]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _results(tmp_path: Path) -> P.Numbers:
    _write(tmp_path / "r/grid.csv", "cell,seed,partition,polarity_auroc\nA,1,test,0.50\nA,2,test,0.60\nA,3,test,0.70\nB,1,test,0.90\nA,1,val,0.10\n")
    _write(tmp_path / "r/other.csv", "cell,seed,partition,polarity_auroc\nA,4,test,0.80\n")
    _write(tmp_path / "r/a.json", json.dumps({"x": {"k.with.dots": 0.1234, "ci": [0.1, 0.2]}, "n": 12345, "flag": True, "rate": 0.125, "d": -0.036}))
    for seed, v in ((1, 0.2), (2, 0.4)):
        _write(tmp_path / f"r/runs/m_s{seed}/result.json", json.dumps({"metrics": {"test": {"polarity_auroc": v}}}))
    _write(tmp_path / "r/temporal.json", json.dumps({"results": {"m_s1": {"harm_auroc": 0.4}, "m_s2": {"harm_auroc": 0.6}, "prior": {"harm_auroc": 0.5}}}))
    return P.Numbers(tmp_path)


def test_formats():
    assert P.fmt(0.5, "f3") == "0.500" and P.fmt(12345, "int") == "12,345" and P.fmt(0.125, "pct1") == "12.5%"
    assert P.fmt(0.008, "sgn3") == "+0.008" and P.fmt(-0.036, "sgn3") == "\u22120.036" and P.fmt(None, "f3") == "n/a"
    assert P.fmt(True, "text") == "True"
    with pytest.raises(ValueError):
        P.fmt(1.0, "bogus")


def test_a_json_value_is_read_by_a_path_whose_keys_may_contain_dots(tmp_path):
    N = _results(tmp_path)
    N.json("a", "r/a.json", "x", "k.with.dots")
    N.json("n", "r/a.json", "n", spec="int")
    N.json("d", "r/a.json", "d", spec="sgn3")
    N.json_ci("c", "r/a.json", "x", "k.with.dots", ci=("x", "ci"))
    assert N.entries["a"]["s"] == "0.123" and N.entries["n"]["s"] == "12,345" and N.entries["d"]["s"] == "\u22120.036"
    assert N.entries["c"]["s_ci"] == "0.123 [0.100, 0.200]"
    assert "r/a.json" in N.read_files and N.entries["a"]["src"].startswith("r/a.json :: x/k.with.dots")


def test_csv_rows_are_averaged_over_the_seeds_that_match_and_a_repeated_seed_is_an_error(tmp_path):
    N = _results(tmp_path)
    N.rows("m", [("r/grid.csv", {"cell": "A", "partition": "test"}), ("r/other.csv", {"cell": "A", "partition": "test"})], "polarity_auroc")
    e = N.entries["m"]
    assert e["n"] == 4 and e["s"] == "0.650" and e["s_range"] == "0.500\u20130.800" and e["s_sd"].startswith("0.650 \u00b1 ")
    with pytest.raises(ValueError):
        N.rows("dup", [("r/grid.csv", {"cell": "A", "partition": "test"}), ("r/grid.csv", {"cell": "A", "partition": "test"})], "polarity_auroc")
    with pytest.raises(LookupError):
        N.rows("none", [("r/grid.csv", {"cell": "Z"})], "polarity_auroc")


def test_a_single_run_shows_the_value_alone_never_a_zero_spread(tmp_path):
    N = _results(tmp_path)
    N.rows("one", [("r/grid.csv", {"cell": "B", "partition": "test"})], "polarity_auroc")
    assert N.entries["one"]["s_sd"] == "0.900" and N.entries["one"]["sd"] is None


def test_runs_and_temporal_families_are_gathered_by_name(tmp_path):
    N = _results(tmp_path)
    N.runs("r", "r/runs/m_s*", "polarity_auroc")
    N.temporal("t", "r/temporal.json", "m")
    N.temporal("p", "r/temporal.json", "prior")
    assert N.entries["r"]["s"] == "0.300" and N.entries["t"]["s"] == "0.500" and N.entries["t"]["n"] == 2 and N.entries["p"]["n"] == 1
    with pytest.raises(LookupError):
        N.temporal("x", "r/temporal.json", "missing")


def test_calc_and_table_cells_use_the_registered_forms_and_a_key_cannot_be_registered_twice(tmp_path):
    N = _results(tmp_path)
    N.json("a", "r/a.json", "x", "k.with.dots")
    N.rows("m", [("r/grid.csv", {"cell": "A", "partition": "test"})], "polarity_auroc")
    N.calc("twice", lambda n: 2 * n.v("a"))
    N.table("t", ["model", "value"], [["row", "@m:sd"], ["other", "@a"], ["plain", "text"]])
    assert N.tables["t"]["rows"] == [["row", N.entries["m"]["s_sd"]], ["other", "0.123"], ["plain", "text"]]
    assert N.tables["t"]["keys"] == ["a", "m"] and N.entries["twice"]["s"] == "0.247"
    with pytest.raises(KeyError):
        N.json("a", "r/a.json", "x", "k.with.dots")


def test_row_interval_and_count_read_single_rows_intervals_and_distinct_runs(tmp_path):
    N = _results(tmp_path)
    _write(tmp_path / "r/heads.csv", "cell,head,polarity_auroc\nh,ind,0.5\nh,diff,0.6\n")
    _write(tmp_path / "r/s.json", json.dumps({"m": {"mean": 0.64, "lo": 0.6, "hi": 0.7}}))
    N.row("h", "r/heads.csv", {"cell": "h", "head": "diff"}, "polarity_auroc")
    N.json_interval("i", "r/s.json", "m")
    N.count("runs", ["r/grid.csv", "r/other.csv"], where={"partition": "test"})
    N.count("cells", ["r/grid.csv"], unique=("cell",), where={"partition": "test"})
    assert N.entries["h"]["s"] == "0.600" and N.entries["i"]["s_ci"] == "0.640 [0.600, 0.700]"
    assert N.entries["runs"]["v"] == 5 and N.entries["cells"]["v"] == 2  # four test rows in grid.csv (A: 3 seeds, B: 1) plus one in other.csv; cells A and B
    with pytest.raises(LookupError):
        N.row("two", "r/grid.csv", {"cell": "A"}, "polarity_auroc")  # several rows match


def test_a_chart_holds_bar_fractions_on_its_axis_and_where_the_coin_flip_line_goes(tmp_path):
    N = _results(tmp_path)
    N.json("a", "r/a.json", "x", "k.with.dots")  # 0.1234
    N.json("n", "r/a.json", "rate")  # 0.125
    N.json("d", "r/a.json", "d")  # -0.036
    N.chart("c", [("one", "a", "model"), ("two", "n", "rule", True), ("below the axis", "d", "model")], lo=0.0, hi=0.5, chance=0.25, ticks=(0.0, 0.25, 0.5),
            legend=[("model", "Trained model")])
    c = N.charts["c"]
    assert [r["frac"] for r in c["rows"]] == [pytest.approx(0.2468), pytest.approx(0.25), 0.0]  # a value below the axis is clipped to zero
    assert c["chance"] == 0.5 and [t["label"] for t in c["ticks"]] == ["0.0", "0.2", "0.5"] and c["legend"] == [{"group": "model", "label": "Trained model"}]
    assert [r["gap"] for r in c["rows"]] == [False, True, False] and c["keys"] == ["a", "d", "n"]
    assert c["rows"][1]["s"] == "0.125" and c["rows"][2]["s"] == "\u22120.036"


def test_table_widths_default_to_a_wide_first_column(tmp_path):
    N = _results(tmp_path)
    N.json("a", "r/a.json", "rate")
    N.table("t", ["name", "v"], [["x", "@a"]])
    N.table("u", ["name", "v"], [["x", "@a"]], widths=["auto", "2fr"])
    assert N.tables["t"]["widths"] == ["2.6fr", "1fr"] and N.tables["u"]["widths"] == ["auto", "2fr"]


# ----------------------------------------------------------------------------- lint


def test_lint_flags_decimals_thousands_percentages_and_whole_numbers():
    text = "A score of 0.944 on 45,183 pairs, 50% of them, in 1118 diseases."
    kinds = [p.split("typed ")[1].split(" ")[0] for p in P.lint_typst(text)]
    assert kinds == ["decimal", "thousands", "percentage", "whole"]


def test_lint_lets_through_numbers_that_are_not_results():
    ok = "\n".join([
        "// a comment with 0.944 in it",
        '#set text(size: 10pt)', '#let x = 2.5', '#import "lib.typ": num', '#bibliography("refs.bib")',
        '#figure(image("figures/fig12.png", width: 100%), caption: [Plain.])',
        "#v(0.3em)", "#todo[note 0.5 and 100 pairs] and the text goes on",
        "Math $rho = 0.5$ and raw `n = 100` and a string #num(\"a.b\") and Hits\\@10 and @sec-12.", "OptimusKG v3.2 is used.",
        "Allowed on purpose 0.5 // lint-ok",
        "Three seeds, 5 splits and one half.",
    ])
    assert P.lint_typst(ok) == []


def test_lint_checks_both_keys_of_a_range():
    assert P.lint_typst('#numto("good", "bad")', known_keys={"good"}) == ["unknown number key 'bad'"]
    assert P.lint_typst('#numto("good", "good")', known_keys={"good"}) == []


def test_lint_checks_keys_tables_and_charts_against_the_numbers_file():
    text = '#num("good") #numsd("bad") #jtable("t") #jtable("missing") #jchart("c") #jchart("nope")'
    assert P.lint_typst(text, known_keys={"good"}, known_tables={"t"}, known_charts={"c"}) == ["unknown number key 'bad'", "unknown table 'missing'", "unknown chart 'nope'"]


def test_lint_skips_a_nested_todo_block_but_not_the_text_after_it():
    text = "#todo[a [nested 12.5] block] then 0.75 follows"
    assert P.lint_typst(text) == ["line 1: typed decimal '0.75'"]


# ----------------------------------------------------------------------------- the real paper


needs_results = pytest.mark.skipif(not (REPO / "results/1.0/decision_gate.json").exists(), reason="result files not present")


@needs_results
def test_numbers_file_matches_the_result_files_and_the_paper_has_no_typed_number():
    built = P.write(REPO, "1.0")
    on_disk = json.loads((REPO / "paper/numbers.json").read_text(encoding="utf-8"))
    assert built == on_disk, "paper/numbers.json is stale: run python -m polarity.paper_numbers"
    assert P.lint_typst((REPO / "paper/paper.typ").read_text(encoding="utf-8"), on_disk["values"], on_disk["tables"], on_disk["charts"]) == []


@needs_results
def test_every_number_records_where_it_came_from_and_no_cell_is_missing():
    data = json.loads((REPO / "paper/numbers.json").read_text(encoding="utf-8"))
    assert all(e["src"] and e["s"] != "n/a" for e in data["values"].values())
    assert all(all(cell and cell != "n/a" for row in t["rows"] for cell in row) for t in data["tables"].values())
    assert all(all(0.0 <= r["frac"] <= 1.0 for r in c["rows"]) and c["rows"] for c in data["charts"].values())
    assert set(data["sources"]) >= {"results/1.0/decision_gate.json", "data/releases/1.0/manifest.json"}


def test_every_citation_resolves_every_entry_is_cited_and_no_author_is_missing():
    """P4: the bibliography and the paper agree, and no entry is a placeholder."""
    import re
    bib = (REPO / "paper/refs.bib").read_text(encoding="utf-8")
    keys = re.findall(r"^@\w+\{([\w-]+),", bib, re.M)
    text = (REPO / "paper/paper.typ").read_text(encoding="utf-8")
    cited = set(re.findall(r"(?<![\w@])@([a-z][a-z0-9_]*)(?![\w-])", text))  # a label such as @sec-intro has a hyphen and is not a citation
    assert sorted(cited - set(keys)) == [] and sorted(set(keys) - cited) == [], (sorted(cited - set(keys)), sorted(set(keys) - cited))
    assert len(keys) == len(set(keys))
    assert not re.search(r"omitted|unverified|\bTODO\b", bib, re.I) and "title={" in bib
    assert all("author={" in entry and "year={" in entry for entry in re.split(r"\n@", bib)[1:])
