"""Every number in the paper, read from the result files (P1).

    python -m polarity.paper_numbers                 # write paper/numbers.json
    python -m polarity.paper_numbers --check         # fail if paper/numbers.json is out of date with results/ and the release
    python -m polarity.paper_numbers --lint          # fail if paper/paper.typ has a typed number or an unknown key

The paper never contains a result typed by hand. ``paper/lib.typ`` loads ``paper/numbers.json`` and gives ``num("key")``
(the number as text), ``numsd``, ``numrange``, ``numci``, ``numto("a", "b")`` and ``jtable("name")`` (a whole table). Each entry in the file records the
result file and the path inside it that it came from, and the file records the release manifest hash and the sha256 of
every result file it read, so a stale file is found by ``--check``.

To add a number, register it in ``build()`` with one of ``Numbers.json`` (one value from a JSON file), ``Numbers.rows``
(a column of a CSV, summarised over seeds), ``Numbers.runs`` (a metric from several run folders) or ``Numbers.calc`` (from
numbers already registered). Rebuild the file, then use ``#num("the.key")`` in the paper.

Lint: in ``paper.typ`` any decimal, any number with a thousands separator, any percentage and any whole number of two or
more digits is an error, except in comments, ``#todo[...]``, maths, raw text, quoted strings, ``#set``/``#show``/``#let``/
``#import`` lines, layout arguments such as ``width: 100%``, version strings such as ``v3.2``, and lines that end in
``// lint-ok``.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


NUMBERS_FILE = "numbers.json"
SPLIT_LABELS = {"warm": "warm", "cold_drug_tanimoto": "cold drug (Tanimoto)", "cold_drug_umap": "cold drug (UMAP)",
                "cold_drug_target_atc": "cold drug (target/ATC)", "double_cold": "double cold"}


# ----------------------------------------------------------------------------- formatting


def fmt(v: float | int | str | bool | None, spec: str) -> str:
    """Text for a number. ``f1``/``f2``/``f3`` decimals, ``pct1`` a percentage, ``int`` thousands separators, ``sgn3`` signed."""
    if v is None:
        return "n/a"
    if spec == "text":
        return str(v)
    if spec == "int":
        return f"{int(round(v)):,}"
    if spec.startswith("pct"):
        return f"{100 * v:.{int(spec[3:] or 1)}f}%"
    if spec.startswith("sgn"):
        return f"{v:+.{int(spec[3:] or 3)}f}".replace("-", "\u2212")
    if spec.startswith("f"):
        return f"{v:.{int(spec[1:])}f}".replace("-", "\u2212")
    raise ValueError(f"unknown format {spec!r}")


def summarise(vals: Sequence[float]) -> dict[str, float]:
    return {"mean": statistics.fmean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0, "min": min(vals), "max": max(vals), "n": len(vals)}


# ----------------------------------------------------------------------------- the registry


class Numbers:
    """Collects named numbers, each with the file and path it came from."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else Path(".")
        self.entries: dict[str, dict[str, Any]] = {}
        self.tables: dict[str, dict[str, Any]] = {}
        self.charts: dict[str, dict[str, Any]] = {}
        self.read_files: dict[str, str] = {}
        self._json: dict[Path, Any] = {}
        self._csv: dict[Path, list[dict[str, str]]] = {}

    # -- reading
    def _rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix() if p.is_absolute() and self.root in p.parents else p.as_posix()

    def _note(self, p: Path) -> None:
        self.read_files[self._rel(p)] = hashlib.sha256(p.read_bytes()).hexdigest()

    def load_json(self, rel: str) -> Any:
        p = self.root / rel
        if p not in self._json:
            self._json[p] = json.loads(p.read_text(encoding="utf-8"))
            self._note(p)
        return self._json[p]

    def load_csv(self, rel: str) -> list[dict[str, str]]:
        p = self.root / rel
        if p not in self._csv:
            self._csv[p] = list(csv.DictReader(p.open(encoding="utf-8")))
            self._note(p)
        return self._csv[p]

    # -- registering
    def _put(self, key: str, value: Any, spec: str, src: str, **extra: Any) -> None:
        if key in self.entries:
            raise KeyError(f"duplicate number key {key!r}")
        entry: dict[str, Any] = {"v": value, "s": fmt(value, spec) if not isinstance(value, bool) else str(value).lower(), "src": src}
        for name, v in extra.items():
            entry[name] = v
        self.entries[key] = entry

    def v(self, key: str) -> Any:
        return self.entries[key]["v"]

    def json(self, key: str, rel: str, *path: str | int, spec: str = "f3") -> None:
        """One value from a JSON file; ``path`` is the list of keys and indices (keys may contain dots)."""
        obj = self.load_json(rel)
        for p in path:
            obj = obj[p]
        self._put(key, obj, spec, f"{rel} :: {'/'.join(str(p) for p in path)}")

    def json_ci(self, key: str, rel: str, *path: str | int, spec: str = "f3", ci: Sequence[str | int] = ()) -> None:
        """A JSON value plus its interval, found at ``ci`` (a path of its own) as ``[lo, hi]``."""
        val, interval = self.load_json(rel), self.load_json(rel)
        for p in path:
            val = val[p]
        for p in ci:
            interval = interval[p]
        lo, hi = interval
        self._put(key, val, spec, f"{rel} :: {'/'.join(str(p) for p in path)}", s_ci=f"{fmt(val, spec)} [{fmt(lo, spec)}, {fmt(hi, spec)}]", lo=lo, hi=hi)

    def json_interval(self, key: str, rel: str, *path: str | int, spec: str = "f3") -> None:
        """The object at ``path`` holds ``mean``, ``lo`` and ``hi`` (a bootstrap interval)."""
        obj = self.load_json(rel)
        for p in path:
            obj = obj[p]
        self._put(key, obj["mean"], spec, f"{rel} :: {'/'.join(str(p) for p in path)}", lo=obj["lo"], hi=obj["hi"],
                  s_ci=f"{fmt(obj['mean'], spec)} [{fmt(obj['lo'], spec)}, {fmt(obj['hi'], spec)}]")

    def row(self, key: str, rel: str, where: Mapping[str, str], col: str, spec: str = "f3") -> None:
        """One column of the single CSV row that matches ``where`` (for files without seeds)."""
        hit = [r for r in self.load_csv(rel) if all(r.get(k) == v for k, v in where.items())]
        if len(hit) != 1:
            raise LookupError(f"{key}: {len(hit)} rows in {rel} for {dict(where)}, expected one")
        self._put(key, float(hit[0][col]), spec, f"{rel} :: {dict(where)} :: {col}")

    def count(self, key: str, rels: Sequence[str], unique: Sequence[str] = ("cell", "seed"), where: Mapping[str, str] | None = None) -> None:
        """How many different (file, ``unique`` columns) combinations the matching CSV rows hold."""
        seen = {(rel, *(r[c] for c in unique)) for rel in rels for r in self.load_csv(rel) if all(r.get(k) == v for k, v in (where or {}).items())}
        self._put(key, len(seen), "int", f"{', '.join(rels)} :: distinct {'/'.join(unique)}")

    def _spread(self, key: str, vals: Sequence[float], spec: str, src: str) -> None:
        st = summarise(vals)
        one = st["n"] == 1  # a single run has no spread: show the value alone, never "x +- 0.000"
        self._put(key, st["mean"], spec, src, sd=None if one else st["sd"], min=st["min"], max=st["max"], n=st["n"],
                  s_sd=fmt(st["mean"], spec) if one else f"{fmt(st['mean'], spec)} \u00b1 {fmt(st['sd'], spec)}",
                  s_range=fmt(st["mean"], spec) if one else f"{fmt(st['min'], spec)}\u2013{fmt(st['max'], spec)}")

    def rows(self, key: str, sources: Sequence[tuple[str, Mapping[str, str]]], col: str, spec: str = "f3") -> None:
        """Mean over seeds of a CSV column, from the rows that match the filters in each source file."""
        vals, seeds, src = [], [], []
        for rel, where in sources:
            hit = [r for r in self.load_csv(rel) if all(r.get(k) == v for k, v in where.items())]
            if not hit:
                raise LookupError(f"{key}: no rows in {rel} for {dict(where)}")
            vals += [float(r[col]) for r in hit if r.get(col) not in (None, "")]
            seeds += [r["seed"] for r in hit]
            src.append(f"{rel} :: {dict(where)} :: {col}")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{key}: a seed appears twice in {seeds}")
        self._spread(key, vals, spec, "; ".join(src))

    def runs(self, key: str, pattern: str, col: str, spec: str = "f3") -> None:
        """Mean over run folders (``pattern`` is a glob) of ``metrics.test[col]`` in each ``result.json``."""
        files = sorted(glob.glob(str(self.root / pattern / "result.json")))
        if not files:
            raise LookupError(f"{key}: no run folders match {pattern}")
        vals = []
        for f in files:
            rel = self._rel(Path(f))
            vals.append(self.load_json(rel)["metrics"]["test"][col])
        self._spread(key, vals, spec, f"{pattern}/result.json :: metrics/test/{col} ({len(files)} runs)")

    def temporal(self, key: str, rel: str, family: str, col: str = "harm_auroc", spec: str = "f3") -> None:
        """Mean over seeds of one temporal-test metric for a model family (the run names without the seed)."""
        res = self.load_json(rel)["results"]
        names = [n for n in res if re.sub(r"_s\d+$", "", n) == family]
        if not names:
            raise LookupError(f"{key}: no temporal runs for {family}")
        self._spread(key, [res[n][col] for n in names], spec, f"{rel} :: {family}_s* :: {col} ({len(names)} runs)")

    def calc(self, key: str, fn: Callable[["Numbers"], float | str], spec: str = "f3") -> None:
        self._put(key, fn(self), spec, "computed from other keys")

    def table(self, name: str, header: Sequence[str], rows: Sequence[Sequence[str]], align: Sequence[str] | None = None,
              widths: Sequence[str] | None = None) -> None:
        """A table whose cells are keys (``"@kge.cold.x.polarity"`` takes ``s_sd`` of that key as ``"@kge.cold.x.polarity:sd"``)."""
        cells, used = [], []
        for r in rows:
            out = []
            for c in r:
                if c.startswith("@"):
                    k, _, form = c[1:].partition(":")
                    e = self.entries[k]
                    out.append(e.get({"sd": "s_sd", "range": "s_range", "ci": "s_ci"}.get(form, "s"), e["s"]))
                    used.append(k)
                else:
                    out.append(c)
            cells.append(out)
        self.tables[name] = {"header": list(header), "rows": cells, "align": list(align or ["left"] + ["center"] * (len(header) - 1)),
                             "widths": list(widths or ["2.6fr"] + ["1fr"] * (len(header) - 1)), "keys": sorted(set(used))}

    def chart(self, name: str, rows: Sequence[Sequence[Any]], lo: float, hi: float, chance: float | None = None,
              ticks: Sequence[float] = (), legend: Sequence[tuple[str, str]] = ()) -> None:
        """A horizontal bar chart. ``rows`` are ``(label, key, group[, gap])``; the bar is the key's value on the axis ``lo`` to ``hi``.

        ``group`` picks the colour in ``lib.typ`` (model, rule or llm); ``gap`` leaves a little space above the row. The
        paper draws it with ``#jchart("name")``, so a chart holds no number the paper typed.
        """
        out = []
        for label, key, group, *rest in rows:
            e = self.entries[key]
            out.append({"label": label, "key": key, "v": e["v"], "s": e["s"], "group": group, "gap": bool(rest and rest[0]),
                        "frac": min(1.0, max(0.0, (e["v"] - lo) / (hi - lo)))})
        self.charts[name] = {"rows": out, "lo": lo, "hi": hi, "chance": None if chance is None else (chance - lo) / (hi - lo),
                             "ticks": [{"frac": (t - lo) / (hi - lo), "label": fmt(t, "f1")} for t in ticks],
                             "legend": [{"group": g, "label": text} for g, text in legend], "keys": sorted({r["key"] for r in out})}

    def to_json(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        return {"release": manifest.get("version"), "manifest_files": {k: v["sha256"] for k, v in manifest.get("files", {}).items()},
                "sources": dict(sorted(self.read_files.items())), "values": dict(sorted(self.entries.items())), "tables": self.tables, "charts": self.charts}


# ----------------------------------------------------------------------------- the catalogue


KGE_FAMILIES = {  # name -> (label, where its cold-drug seeds live)
    "uniform_joint": ("uniform negatives", [("neg_sampling_grid/stage1", "uniform_joint"), ("neg_sampling_grid_baselines/stage2", "uniform_joint")]),
    "uniform_decoupled": ("uniform negatives, decoupled heads", [("neg_sampling_grid/stage1", "uniform_decoupled"), ("neg_sampling_grid_baselines/stage2", "uniform_decoupled")]),
    "contra_a050": ("50% contraindication negatives", [("neg_sampling_grid/stage2", "contra_global_static_a0.50")]),
    "proposed": ("decoupled curriculum loss (ours)", [("neg_sampling_grid/proposed", "proposed_a0.25_lc0.5")]),
}
TEMPORAL_FAMILIES = {"uniform_joint": "uniform_joint", "uniform_decoupled": "uniform_decoupled", "contra_a050": "contra_global_static_a0.50",
                     "proposed": "proposed_a0.25_lc0.5", "tt_ind_only": "ind_only_cold_drug_tanimoto", "tt_joint_contra": "joint_contra_cold_drug_tanimoto",
                     "tt_decoupled": "decoupled_cold_drug_tanimoto", "degree_prior": "degree_prior", "contra_count_prior": "contra_count_prior"}
TT_VARIANTS = {"ind_only": "two-tower, indications only", "joint_contra": "two-tower, joint contraindication negatives", "decoupled": "two-tower, decoupled heads"}
LLM_MODELS = {"qwen3_8b": "Qwen3 8B", "medgemma2_e4b": "MedGemma 2 4B", "gemma4_e4b": "Gemma 4 E4B"}
GRID = "results/1.0"


def _grid(rel: str) -> str:
    return f"{GRID}/{rel}/grid_results.csv"


def build(root: Path | str = ".", release: str = "1.0") -> Numbers:
    N = Numbers(Path(root))
    R = f"results/{release}"

    # -- the benchmark
    man = N.load_json(f"data/releases/{release}/manifest.json")
    N.json("bench.n_drugs", f"data/releases/{release}/manifest.json", "n_drugs", spec="int")
    N.json("bench.n_disease_nodes", f"data/releases/{release}/manifest.json", "files", "disease_features.parquet", "rows", spec="int")
    N.json("bench.n_label_rows", f"data/releases/{release}/manifest.json", "files", "labels_safety.parquet", "rows", spec="int")
    N.json("bench.n_matched_pairs", f"data/releases/{release}/manifest.json", "files", "matched_pairs.parquet", "rows", spec="int")
    for tier in man["tier_counts"]:
        N.json(f"bench.tier.{tier}", f"data/releases/{release}/manifest.json", "tier_counts", tier, spec="int")
    N.json("bench.leakage_all_pass", f"data/releases/{release}/manifest.json", "leakage_all_pass", spec="text")
    for split, tag in (("warm", "warm"), ("cold_drug_tanimoto", "cold")):
        N.json(f"bench.{tag}.n_diseases", f"{R}/cpu_baselines/summary.json", "priors", split, "_n", "diseases", spec="int")
        N.json(f"bench.{tag}.n_pairs", f"{R}/cpu_baselines/summary.json", "priors", split, "_n", "matched_pairs", spec="int")

    # -- disease-blind priors (the shortcut story)
    for split, tag in (("warm", "warm"), ("cold_drug_tanimoto", "cold")):
        for prior in ("degree_prior", "ind_count_prior", "contra_count_prior"):
            for col, name in (("polarity_auroc", "polarity"), ("matched_pair_acc", "pair_acc"), ("sc_matched_n_ind", "matched_n_ind"), ("sc_matched_degree", "matched_degree")):
                v = N.load_json(f"{R}/cpu_baselines/summary.json")["priors"][split][prior].get(col)
                if v is not None:
                    N.json(f"prior.{tag}.{prior[:-6]}.{name}", f"{R}/cpu_baselines/summary.json", "priors", split, prior, col)
    dl = f"{R}/drug_level/summary.json"
    for prior in ("no_targets", "few_targets"):
        N.json(f"prior.cold.{prior}.polarity", dl, "priors", f"{prior}_prior", "polarity_auroc")
        N.json(f"prior.cold.{prior}.pair_acc", dl, "pair_asymmetry", f"{prior}_prior_matched_pair_acc")

    # -- deep models: warm and cold, KGE and two-tower
    metrics = (("polarity_auroc", "polarity"), ("hits_at_10", "hits10"), ("harm_at_10", "harm10"), ("matched_pair_acc", "pair_acc"),
               ("sc_within_drug", "within_drug"), ("sc_matched_degree", "matched_degree"))
    for fam, (_, sources) in KGE_FAMILIES.items():
        for col, name in metrics:
            N.rows(f"kge.cold.{fam}.{name}", [(_grid(d), {"cell": c, "partition": "test"}) for d, c in sources], col)
    warm_sources = {"uniform_joint": [("neg_sampling_grid_baselines/stage2_warm", "uniform_joint")], "uniform_decoupled": [("neg_sampling_grid_baselines/stage2_warm", "uniform_decoupled")],
                    "contra_a050": [("neg_sampling_grid/stage2_warm", "contra_global_static_a0.50")], "proposed": [("neg_sampling_grid/proposed_warm", "proposed_a0.25_lc0.5")]}
    for fam, sources in warm_sources.items():
        for col, name in metrics:
            N.rows(f"kge.warm.{fam}.{name}", [(_grid(d), {"cell": c, "partition": "test"}) for d, c in sources], col)
    for variant in TT_VARIANTS:
        for split, tag in (("warm", "warm"), ("cold_drug_tanimoto", "cold")):
            for col, name in metrics:
                N.runs(f"tt.{tag}.{variant}.{name}", f"{R}/twotower/{variant}_{split}_s*", col)
    for fam in warm_sources:
        N.rows(f"kge.warm.{fam}.matched_n_ind", [(_grid(d), {"cell": c, "partition": "test"}) for d, c in warm_sources[fam]], "sc_matched_n_ind")
    for variant in TT_VARIANTS:
        N.runs(f"tt.warm.{variant}.matched_n_ind", f"{R}/twotower/{variant}_warm_s*", "sc_matched_n_ind")
    N.json("within.n_drugs_cold", f"{R}/twotower/decoupled_cold_drug_tanimoto_s42/result.json", "metrics", "test", "sc_n_within_drug", spec="int")
    N.json("within.n_drugs_warm", f"{R}/twotower/decoupled_warm_s42/result.json", "metrics", "test", "sc_n_within_drug", spec="int")
    for cfg in ("hidden", "out_dim", "epochs", "neg_per_pos"):
        N.json(f"tt.cfg.{cfg}", f"{R}/twotower/ind_only_warm_s42/result.json", "config", cfg, spec="int")
    N.json("tt.cfg.lr", f"{R}/twotower/ind_only_warm_s42/result.json", "config", "lr")
    for split in ("warm", "cold_drug_tanimoto", "cold_drug_umap", "cold_drug_target_atc", "double_cold"):
        N.json(f"bench.split.{split}.pairs", f"{R}/cpu_baselines/summary.json", "priors", split, "_n", "matched_pairs", spec="int")
        N.json(f"bench.split.{split}.diseases", f"{R}/cpu_baselines/summary.json", "priors", split, "_n", "diseases", spec="int")
        for prior, name in (("ind_count_prior", "ind_count"), ("degree_prior", "degree")):
            N.json(f"prior.split.{split}.{name}", f"{R}/cpu_baselines/summary.json", "priors", split, prior, "polarity_auroc")
    warm_polarity = [e["v"] for k, e in N.entries.items() if re.fullmatch(r"(kge|tt)\.warm\.\w+\.polarity", k)]
    N.calc("warm.models_min", lambda n: min(warm_polarity))
    N.calc("warm.models_max", lambda n: max(warm_polarity))
    N.calc("warm.gap_to_ind_count", lambda n: n.v("prior.warm.ind_count.polarity") - max(warm_polarity))
    for tag, fams in (("kge", ("uniform_joint", "contra_a050", "proposed")), ("tt", tuple(TT_VARIANTS))):
        vals = [N.v(f"{tag}.warm.{f}.matched_n_ind") for f in fams]
        N.calc(f"warm.{tag}_matched_min", lambda n, v=vals: min(v))
        N.calc(f"warm.{tag}_matched_max", lambda n, v=vals: max(v))
    cold_kge = [e["v"] for k, e in N.entries.items() if re.fullmatch(r"kge\.cold\.\w+\.polarity", k)]
    N.calc("cold.kge_min", lambda n: min(cold_kge))
    N.calc("cold.kge_max", lambda n: max(cold_kge))

    # -- the pre-registered gate
    gate = f"{R}/decision_gate.json"
    N.json("gate.verdict", gate, "verdict", spec="text")
    N.json("gate.baseline", gate, "baseline_cell", spec="text")
    N.json("gate.candidate", gate, "candidate_cell", spec="text")
    N.json("gate.margin", gate, "rule", "margin")
    N.json("gate.hits_tol", gate, "rule", "hits_tol")
    for m, name in (("hits_at_10", "hits10"), ("harm_at_10", "harm10"), ("sc_within_drug", "within_drug"), ("sc_matched_degree", "matched_degree"), ("polarity_auroc", "polarity")):
        N.json(f"gate.diff.{name}", gate, "mean_paired_diff", m, spec="sgn3")
    for chk in ("polarity_gain", "harm_gain", "seed_consistent", "hits_preserved"):
        N.json(f"gate.check.{chk}", gate, "checks", chk, spec="text")

    # -- the negative-sampling grid: scale, plain-negatives baselines, heads ablation
    grid_dirs = ["neg_sampling_grid/stage1", "neg_sampling_grid/stage2", "neg_sampling_grid/proposed", "neg_sampling_grid/stage2_warm", "neg_sampling_grid/proposed_warm",
                 "neg_sampling_grid/stage2_cold_drug_umap", "neg_sampling_grid/stage2_cold_drug_target_atc", "neg_sampling_grid/stage2_double_cold",
                 "neg_sampling_grid_baselines/stage2", "neg_sampling_grid_baselines/stage2_warm"]
    N.count("grid.stage1.cells", [_grid("neg_sampling_grid/stage1")], unique=("cell",), where={"partition": "test"})
    N.count("grid.stage2.cells", [_grid("neg_sampling_grid/stage2")], unique=("cell",), where={"partition": "test"})
    N.count("grid.proposed.cells", [_grid("neg_sampling_grid/proposed")], unique=("cell",), where={"partition": "test"})
    N.count("grid.total_runs", [_grid(d) for d in grid_dirs], where={"partition": "test"})
    N.json("grid.dim", f"{R}/neg_sampling_grid/stage2/contra_global_static_a0.50_s42/result.json", "config", "dim", spec="int")
    N.json("grid.epochs", f"{R}/neg_sampling_grid/stage2/contra_global_static_a0.50_s42/result.json", "config", "epochs", spec="int")
    N.json("grid.n_neg", f"{R}/neg_sampling_grid/stage2/contra_global_static_a0.50_s42/result.json", "config", "n_neg", spec="int")
    for other, name in (("contra_a050", "contra_minus_uniform"), ("proposed", "proposed_minus_uniform")):
        for col in ("polarity", "hits10", "pair_acc", "within_drug", "matched_degree"):
            N.calc(f"kge.cold.{name}.{col}", lambda n, o=other, c=col: n.v(f"kge.cold.{o}.{c}") - n.v(f"kge.cold.uniform_joint.{c}"), spec="sgn3")
        for col in ("polarity", "hits10", "within_drug"):
            N.calc(f"kge.warm.{name}.{col}", lambda n, o=other, c=col: n.v(f"kge.warm.{o}.{c}") - n.v(f"kge.warm.uniform_joint.{c}"), spec="sgn3")
    heads = f"{R}/kge_heads/heads_results.csv"
    for model in ("rotate", "complex"):
        for split, tag in (("warm", "warm"), ("cold_drug_tanimoto", "cold")):
            for head in ("ind", "diff"):
                for col, name in (("polarity_auroc", "polarity"), ("hits_at_10", "hits10"), ("matched_pair_acc", "pair_acc")):
                    N.row(f"heads.{model}.{tag}.{head}.{name}", heads, {"cell": f"heads_{model}_{split}", "head": head}, col)
    N.calc("heads.rotate.cold.diff_gain.polarity", lambda n: n.v("heads.rotate.cold.diff.polarity") - n.v("heads.rotate.cold.ind.polarity"), spec="sgn3")
    N.calc("heads.rotate.cold.diff_gain.hits10", lambda n: n.v("heads.rotate.cold.diff.hits10") - n.v("heads.rotate.cold.ind.hits10"), spec="sgn3")
    N.calc("heads.complex.cold.diff_gain.polarity", lambda n: n.v("heads.complex.cold.diff.polarity") - n.v("heads.complex.cold.ind.polarity"), spec="sgn3")

    # -- the language models and the trained models on the same pairs (X12)
    cmp_ = f"{R}/llm_vs_models/summary.json"
    for key in ("slice_pairs", "slice_diseases", "test_pairs", "test_diseases"):
        N.json(f"cmp.{key}", cmp_, key, spec="int")
    for what in ("slice_share", "test_share"):
        for col in ("reachable_but_invalid", "rare_disease"):
            N.json(f"cmp.{what}.{col}", cmp_, what, col, spec="pct1")
    for fam in N.load_json(cmp_)["models"]:
        N.json_interval(f"cmp.model.{fam}.slice", cmp_, "models", fam, "slice")
        N.json(f"cmp.model.{fam}.full", cmp_, "models", fam, "full_test")
    for name in N.load_json(cmp_)["priors"]:
        N.json_interval(f"cmp.prior.{name}.slice", cmp_, "priors", name, "slice")
        N.json(f"cmp.prior.{name}.full", cmp_, "priors", name, "full_test")

    # -- results by kind of harm (X14)
    pt = f"{R}/per_tier/summary.json"
    TIERS = {"contraindication_abs": "abs", "contraindication_rel": "rel", "withdrawn": "withdrawn", "warning_boxed": "boxed", "all": "all"}
    for split, tag in (("warm", "warm"), ("cold_drug_tanimoto", "cold")):
        for tier, short in TIERS.items():
            N.json(f"tier.{tag}.{short}.pairs", pt, "splits", split, tier, "pairs", spec="int")
            N.json(f"tier.{tag}.{short}.diseases", pt, "splits", split, tier, "diseases", spec="int")
            for scorer in N.load_json(pt)["splits"][split][tier]["scorers"]:
                N.json_interval(f"tier.{tag}.{short}.{scorer}", pt, "splits", split, tier, "scorers", scorer)

    for short in ("abs", "rel", "withdrawn", "boxed", "all"):
        for tag in ("warm", "cold"):
            kge = [N.v(f"tier.{tag}.{short}.{f}") for f in ("uniform_joint", "contra_a050", "proposed")]
            N.calc(f"tier.{tag}.{short}.kge_min", lambda n, v=kge: min(v))
            N.calc(f"tier.{tag}.{short}.kge_max", lambda n, v=kge: max(v))
    for tag in ("warm", "cold"):
        for short in ("abs", "rel", "withdrawn", "boxed"):
            N.calc(f"tier.{tag}.{short}.share", lambda n, t=tag, k=short: n.v(f"tier.{t}.{k}.pairs") / n.v(f"tier.{t}.all.pairs"), spec="pct1")

    # -- the drug-level check (X11)
    N.json("x11.n_diseases", dl, "diseases", spec="int")
    N.json("x11.benefit_no_targets", dl, "pair_asymmetry", "benefit_drug_no_targets", spec="pct1")
    N.json("x11.harm_no_targets", dl, "pair_asymmetry", "harm_drug_no_targets", spec="pct1")
    N.json("x11.exactly_one_no_targets", dl, "pair_asymmetry", "exactly_one_no_targets", spec="pct1")
    for variant in TT_VARIANTS:
        for col, name in (("drug_only_auroc", "drug_only"), ("disease_part_auroc", "disease_part"), ("both_have_targets_auroc", "both_have_targets"), ("corr_drug_score_has_target", "corr_has_target")):
            runs = [r for r in N.load_json(dl)["runs"].values() if r["variant"] == variant]
            N._spread(f"x11.{variant}.{name}", [r[col] for r in runs], "f3", f"{dl} :: runs/{variant}_*/{col} ({len(runs)} runs)")
    N.json("x11.prior_few_targets_both", dl, "priors", "few_targets_prior", "both_have_targets_auroc")
    # the same check on the other three new-drug splits (decoupled two-tower only: the one trained there)
    for split, tag in (("cold_drug_umap", "umap"), ("cold_drug_target_atc", "atc"), ("double_cold", "double")):
        sp = f"{R}/drug_level_splits/{split}/summary.json"
        runs = list(N.load_json(sp)["runs"].values())
        for col, name in (("polarity_auroc", "polarity"), ("drug_only_auroc", "drug_only"), ("disease_part_auroc", "disease_part"), ("both_have_targets_auroc", "both_have_targets"), ("sc_within_drug", "within_drug")):
            N._spread(f"x11.{tag}.{name}", [r[col] for r in runs], "f3", f"{sp} :: runs/*/{col} ({len(runs)} runs)")
        N.json(f"x11.{tag}.few_targets_polarity", sp, "priors", "few_targets_prior", "polarity_auroc")
        N.json(f"x11.{tag}.few_targets_both", sp, "priors", "few_targets_prior", "both_have_targets_auroc")
    for name in ("polarity", "drug_only", "disease_part", "within_drug"):
        vals = [N.v(f"x11.{t}.{name}") for t in ("umap", "atc", "double")]
        N.calc(f"x11.others.{name}_min", lambda n, v=vals: min(v))
        N.calc(f"x11.others.{name}_max", lambda n, v=vals: max(v))

    # -- do the disease-gene edges carry known-drug evidence? (X13)
    lk = f"{R}/gene_leakage/summary.json"
    N.json("leak.release", lk, "open_targets_release", 0, spec="text")
    N.json("leak.diseases_checked", lk, "diseases", "with_genes_and_known", spec="int")
    N.json("leak.share_in_ot", lk, "edges", "share_in_open_targets", spec="pct1")
    N.json("leak.share_need_drug", lk, "edges", "share_need_drug_evidence_of_ours", spec="pct1")
    for var, tag in (("without_drug_evidence", "drug"), ("without_helpful_drug_targets", "helpful")):
        N.json(f"leak.{tag}.diseases", lk, "variants", var, "original", "diseases", spec="int")
        N.json(f"leak.{tag}.pairs", lk, "variants", var, "original", "pairs", spec="int")
        for which, part in (("orig", "original"), ("removed", "removed")):
            N.json_ci(f"leak.{tag}.{which}.pair_acc", lk, "variants", var, part, "matched_pair_acc", ci=("variants", var, part, "matched_pair_acc_ci"))
            N.json_ci(f"leak.{tag}.{which}.polarity", lk, "variants", var, part, "polarity_auroc", ci=("variants", var, part, "polarity_auroc_ci"))
        N.json(f"leak.{tag}.control.pair_acc", lk, "variants", var, "random_control", "matched_pair_acc", "mean")
        N.json(f"leak.{tag}.control.polarity", lk, "variants", var, "random_control", "polarity_auroc", "mean")

    # -- the temporal test
    tcold = f"{R}/prospective_models/temporal_cold_drug_tanimoto.json"
    N.json("temporal.n_flagged_withdrawn", tcold, "flagged_drugs", "withdrawn", spec="int")
    N.json("temporal.n_flagged_boxed", tcold, "flagged_drugs", "warning_boxed", spec="int")
    N.json("temporal.n_pairs", tcold, "delta_pairs_used", spec="int")
    N.json("temporal.n_queries", tcold, "n_queries", spec="int")
    N.json("temporal.n_diseases", tcold, "n_diseases", spec="int")
    N.json("temporal.n_drugs_with_pairs", tcold, "results", next(iter(N.load_json(tcold)["results"])), "cluster_bootstrap", "n_drugs", spec="int")
    for fam, run_family in TEMPORAL_FAMILIES.items():
        N.temporal(f"temporal.cold.{fam}", tcold, run_family)
    kge_means = [N.v(f"temporal.cold.{f}") for f in ("uniform_joint", "uniform_decoupled", "contra_a050", "proposed")]
    N.calc("temporal.cold.kge_min", lambda n: min(kge_means))
    N.calc("temporal.cold.kge_max", lambda n: max(kge_means))
    for split in ("warm", "cold_drug_tanimoto", "cold_drug_umap", "cold_drug_target_atc", "double_cold"):
        rel = f"{R}/prospective_models/temporal_{split}.json"
        res = N.load_json(rel)["results"]
        vals = [r["harm_auroc"] for n, r in res.items() if "prior" not in n]
        N._spread(f"temporal.{split}.all_models", vals, "f3", f"{rel} :: all non-prior runs :: harm_auroc ({len(vals)} runs)")
    for prior in ("degree_prior", "contra_count_prior"):
        e = N.load_json(tcold)["results"][prior]
        N._put(f"temporal.cold.{prior}.ci", e["harm_auroc"], "f3", f"{tcold} :: {prior}", s_ci=f"{fmt(e['harm_auroc'], 'f3')} [{fmt(e['cluster_bootstrap']['ci95'][0], 'f3')}, {fmt(e['cluster_bootstrap']['ci95'][1], 'f3')}]")

    # -- network proximity (X10)
    px = f"{R}/proximity/summary.json"
    for split, tag in (("cold_drug_tanimoto", "cold"), ("double_cold", "double_cold"), ("warm", "warm")):
        N.json_ci(f"prox.{tag}.closest.polarity", px, "splits", split, "proximity_closest", "polarity_auroc", ci=("splits", split, "proximity_closest", "polarity_auroc_ci"))
        N.json(f"prox.{tag}.closest.pair_acc", px, "splits", split, "proximity_closest", "matched_pair_acc")
        N.json(f"prox.{tag}.few_targets.polarity", px, "splits", split, "few_targets_prior", "polarity_auroc")
    N.json("prox.cold.scorable", px, "splits", "cold_drug_tanimoto", "proximity_closest", "matched_pairs_scored", spec="int")
    N.json("prox.cold.total", px, "splits", "cold_drug_tanimoto", "proximity_closest", "matched_pairs_total", spec="int")
    N.json("prox.cold.benefit_touches", px, "overlap", "cold_drug_tanimoto", "benefit_drug_touches_disease_gene", spec="pct1")
    N.json("prox.cold.harm_touches", px, "overlap", "cold_drug_tanimoto", "harm_drug_touches_disease_gene", spec="pct1")

    # -- language models (X7 / L1-L3)
    llm = f"{R}/llm_probe/analysis.json"
    for model in LLM_MODELS:
        for regime in ("zeroshot", "signed", "name_masked"):
            acc = N.load_json(llm)["accuracy"][model][regime]
            N._put(f"llm.{model}.{regime}", acc["mean"], "f3", f"{llm} :: accuracy/{model}/{regime}", s_ci=f"{fmt(acc['mean'], 'f3')} [{fmt(acc['lo'], 'f3')}, {fmt(acc['hi'], 'f3')}]")
        N.calc(f"llm.{model}.drop", lambda n, m=model: n.v(f"llm.{m}.zeroshot") - n.v(f"llm.{m}.name_masked"))
    N.json("llm.n_diseases", llm, "accuracy", "qwen3_8b", "zeroshot", "n_diseases", spec="int")
    for regime, tag in (("zeroshot", "zeroshot"), ("name_masked", "masked")):
        vals = [N.v(f"llm.{m}.{regime}") for m in LLM_MODELS]
        N.calc(f"llm.{tag}_min", lambda n, v=vals: min(v))
        N.calc(f"llm.{tag}_max", lambda n, v=vals: max(v))

    # -- how good the labels are (D6 / D9)
    fda = f"{R}/label_audit/fda_label_check.json"
    for kind in ("strict", "lenient"):
        N.json_ci(f"labels.fda.harm.{kind}", fda, "pairs", "all", kind, "rate", spec="pct1", ci=("pairs", "all", kind, "ci95"))
        N.json_ci(f"labels.fda.control.{kind}", fda, "controls", "all", kind, "rate", spec="pct1", ci=("controls", "all", kind, "ci95"))
    N.json("labels.fda.pairs", fda, "pairs", "all", "pairs", spec="int")

    # -- charts and tables
    KGE3 = (("uniform_joint", "Embedding, plain negatives"), ("contra_a050", "Embedding, harmful-drug negatives"), ("proposed", "Embedding, our new loss"))
    TT3 = (("ind_only", "Two-tower, indications only"), ("joint_contra", "Two-tower, harmful-drug negatives"), ("decoupled", "Two-tower, separate heads"))

    def models(tag: str, col: str) -> list[tuple[str, str, str]]:
        return [(label, f"kge.{tag}.{fam}.{col}", "model") for fam, label in KGE3] + [(label, f"tt.{tag}.{v}.{col}", "model") for v, label in TT3]

    t06 = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    L_RULE, L_MODEL, L_LLM = ("rule", "Rule that ignores the disease"), ("model", "Trained model"), ("llm", "Language model")
    N.chart("seen", models("warm", "polarity") + [("Rule: counts the drug's known uses", "prior.warm.ind_count.polarity", "rule", True)], 0.4, 1.0, 0.5, t06, [L_MODEL, L_RULE])
    N.chart("seen_fair", models("warm", "matched_n_ind") + [("Rule: counts the drug's known uses", "prior.warm.ind_count.matched_n_ind", "rule", True)], 0.4, 1.0, 0.5, t06, [L_MODEL, L_RULE])
    rows = [(f"Seen drugs, {label.split(', ')[1]}", f"kge.warm.{fam}.within_drug", "model", False) for fam, label in KGE3]
    rows += [(f"New drugs, {label.split(', ')[1]}", f"kge.cold.{fam}.within_drug", "model", i == 0) for i, (fam, label) in enumerate(KGE3)]
    N.chart("within", rows, 0.4, 1.0, 0.5, t06, [L_MODEL])
    rows = [("Qwen3 8B, names visible", "llm.qwen3_8b.zeroshot", "llm"), ("MedGemma 2, names visible", "llm.medgemma2_e4b.zeroshot", "llm"), ("Gemma 4, names visible", "llm.gemma4_e4b.zeroshot", "llm"),
            ("Qwen3 8B, names hidden", "llm.qwen3_8b.name_masked", "llm", True), ("MedGemma 2, names hidden", "llm.medgemma2_e4b.name_masked", "llm"), ("Gemma 4, names hidden", "llm.gemma4_e4b.name_masked", "llm")]
    rows += [(label, f"cmp.model.{fam}.slice", "model", i == 0) for i, (fam, label) in enumerate([*KGE3, ("tt_ind_only", TT3[0][1]), ("tt_joint_contra", TT3[1][1]), ("tt_decoupled", TT3[2][1])])]
    rows += [("Rule: no known target", "cmp.prior.no_targets.slice", "rule", True), ("Rule: fewer known targets", "cmp.prior.few_targets.slice", "rule")]
    N.chart("new_pairs", rows, 0.4, 0.9, 0.5, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), [L_LLM, L_MODEL, L_RULE])
    N.chart("lead", [("Whole score", "tt.cold.decoupled.polarity", "model"), ("Drug part only", "x11.decoupled.drug_only", "model"), ("Disease part only", "x11.decoupled.disease_part", "model")],
            0.4, 0.8, 0.5, (0.4, 0.5, 0.6, 0.7, 0.8), [L_MODEL])
    rows = [(label, f"temporal.cold.{fam}", "model") for fam, label in (("uniform_joint", KGE3[0][1]), ("contra_a050", KGE3[1][1]), ("proposed", KGE3[2][1]), ("tt_ind_only", TT3[0][1]), ("tt_joint_contra", TT3[1][1]), ("tt_decoupled", TT3[2][1]))]
    rows += [("Rule: graph degree", "temporal.cold.degree_prior", "rule", True), ("Rule: counts known harmful uses", "temporal.cold.contra_count_prior", "rule")]
    N.chart("temporal", rows, 0.3, 0.7, 0.5, (0.3, 0.4, 0.5, 0.6, 0.7), [L_MODEL, L_RULE])

    TIER_SCORERS = (("uniform_joint", "embedding, plain"), ("contra_a050", "embedding, harmful"), ("tt_decoupled", "two-tower"), ("rule_few_targets", "rule"))
    rows = []
    for short, label in (("abs", "Contraindication"), ("withdrawn", "Withdrawn drug"), ("boxed", "Boxed warning")):
        for i, (sc, name) in enumerate(TIER_SCORERS):
            rows.append((f"{label}: {name}", f"tier.cold.{short}.{sc}", "rule" if sc.startswith("rule") else "model", i == 0 and short != "abs"))
    N.chart("tiers", rows, 0.4, 0.9, 0.5, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), [L_MODEL, L_RULE])

    desc = {"warm": "nothing (the drug's other uses were seen in training)", "cold_drug_tanimoto": "groups of chemically similar drugs", "cold_drug_umap": "clusters of drugs on a 2-D map of their structure",
            "cold_drug_target_atc": "groups of drugs with the same targets or drug class", "double_cold": "both unseen drugs and unseen diseases"}
    N.table("splits", ["test setting", "what the model has never seen", "test pairs", "rule: counts known uses", "rule: graph degree"],
            [[SPLIT_LABELS[sp], desc[sp], f"@bench.split.{sp}.pairs", f"@prior.split.{sp}.ind_count", f"@prior.split.{sp}.degree"] for sp in desc],
            widths=["1.5fr", "3fr", "0.9fr", "1.1fr", "1.1fr"])
    N.table("full_cold", ["model (new drugs)", "overall score", "matched on degree", "same-drug score", "Hits@10", "pair accuracy"],
            [[label, f"@kge.cold.{fam}.polarity:sd", f"@kge.cold.{fam}.matched_degree:sd", f"@kge.cold.{fam}.within_drug:sd", f"@kge.cold.{fam}.hits10:sd", f"@kge.cold.{fam}.pair_acc:sd"] for fam, label in KGE3]
            + [[label, f"@tt.cold.{v}.polarity:sd", f"@tt.cold.{v}.matched_degree:sd", f"@tt.cold.{v}.within_drug:sd", f"@tt.cold.{v}.hits10:sd", f"@tt.cold.{v}.pair_acc:sd"] for v, label in TT3])
    N.table("full_warm", ["model (seen drugs)", "overall score", "matched on known uses", "same-drug score", "Hits@10", "pair accuracy"],
            [[label, f"@kge.warm.{fam}.polarity:sd", f"@kge.warm.{fam}.matched_n_ind:sd", f"@kge.warm.{fam}.within_drug:sd", f"@kge.warm.{fam}.hits10:sd", f"@kge.warm.{fam}.pair_acc:sd"] for fam, label in KGE3]
            + [[label, f"@tt.warm.{v}.polarity:sd", f"@tt.warm.{v}.matched_n_ind:sd", f"@tt.warm.{v}.within_drug:sd", f"@tt.warm.{v}.hits10:sd", f"@tt.warm.{v}.pair_acc:sd"] for v, label in TT3]
            + [["Rule: counts the drug's known uses", "@prior.warm.ind_count.polarity", "@prior.warm.ind_count.matched_n_ind", "-", "-", "@prior.warm.ind_count.pair_acc"]])
    N.table("llm", ["language model", "names visible", "with graph facts added", "names hidden"],
            [[label, f"@llm.{m}.zeroshot:ci", f"@llm.{m}.signed:ci", f"@llm.{m}.name_masked:ci"] for m, label in LLM_MODELS.items()])
    rows = []
    for m, label in LLM_MODELS.items():
        rows += [[f"{label}, names visible", f"@llm.{m}.zeroshot:ci", "not scored"], [f"{label}, names hidden", f"@llm.{m}.name_masked:ci", "not scored"]]
    rows += [[label, f"@cmp.model.{fam}.slice:ci", f"@cmp.model.{fam}.full"] for fam, label in [*KGE3, ("tt_ind_only", TT3[0][1]), ("tt_joint_contra", TT3[1][1]), ("tt_decoupled", TT3[2][1])]]
    rows += [[label, f"@cmp.prior.{name}.slice:ci", f"@cmp.prior.{name}.full"] for name, label in (("no_targets", "Rule: no known target"), ("few_targets", "Rule: fewer known targets"), ("degree", "Rule: graph degree"))]
    N.table("llm_vs_models", ["scorer", "on the language-model pairs", "on all new-drug test pairs"], rows)
    tier_cols = [("abs", "contra-indication"), ("rel", "relative contra-indication"), ("withdrawn", "withdrawn drug"), ("boxed", "boxed warning"), ("all", "all pairs")]
    for tag, title in (("cold", "new drugs"), ("warm", "seen drugs")):
        rows = [["pairs"] + [f"@tier.{tag}.{c}.pairs" for c, _ in tier_cols], ["diseases"] + [f"@tier.{tag}.{c}.diseases" for c, _ in tier_cols]]
        rows += [[label] + [f"@tier.{tag}.{c}.{fam}" for c, _ in tier_cols] for fam, label in
                 [*KGE3, ("tt_ind_only", TT3[0][1]), ("tt_joint_contra", TT3[1][1]), ("tt_decoupled", TT3[2][1]), ("rule_no_targets", "Rule: no known target"), ("rule_few_targets", "Rule: fewer known targets"),
                  ("rule_degree", "Rule: graph degree"), ("rule_ind_count", "Rule: counts known uses")]]
        N.table(f"tiers_{tag}", [f"pair accuracy ({title})"] + [t for _, t in tier_cols], rows, widths=["2.6fr"] + ["1.2fr"] * len(tier_cols))
    N.table("heads", ["model and head (new drugs, one seed)", "overall score", "Hits@10", "pair accuracy"],
            [[f"{label}, {head_label}", f"@heads.{model}.cold.{head}.polarity", f"@heads.{model}.cold.{head}.hits10", f"@heads.{model}.cold.{head}.pair_acc"]
             for model, label in (("rotate", "RotatE"), ("complex", "ComplEx")) for head, head_label in (("ind", "indication head"), ("diff", "indication minus harm head"))])
    return N


def write(root: Path = Path("."), release: str = "1.0") -> dict[str, Any]:
    N = build(root, release)
    man = N.load_json(f"data/releases/{release}/manifest.json")
    return N.to_json(man)


# ----------------------------------------------------------------------------- lint


def _strip_balanced(text: str, opener: str) -> str:
    """Remove ``opener[ ... ]`` with the brackets balanced (Typst content blocks may nest)."""
    out, i = [], 0
    while True:
        j = text.find(opener, i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        k, depth = j + len(opener), 1
        while k < len(text) and depth:
            if text[k] == "\\":
                k += 2
                continue
            depth += {"[": 1, "]": -1}.get(text[k], 0)
            k += 1
        i = k


LAYOUT_ARG = re.compile(r"\b(?:width|height|size|leading|spacing|gutter|columns|inset|margin|x|y|above|below|radius|stroke|weight)\s*:\s*[^,)\]]+")
NUMBER_PATTERNS = (("decimal", re.compile(r"(?<![\w.])\d+\.\d+")), ("thousands", re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+")),
                   ("percentage", re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*\\?%")), ("whole number", re.compile(r"(?<![\w.])\d{2,}(?![\w.])")))


def lint_typst(text: str, known_keys: Iterable[str] = (), known_tables: Iterable[str] = (), known_charts: Iterable[str] = ()) -> list[str]:
    """Typed numbers and unknown ``num("...")`` keys in a Typst source, one message per problem."""
    problems = []
    keys, tables, charts = set(known_keys), set(known_tables), set(known_charts)
    for m in re.finditer(r'#?\b(?:num|numsd|numrange|numci)\(\s*"([^"]+)"', text):
        if keys and m.group(1) not in keys:
            problems.append(f"unknown number key {m.group(1)!r}")
    for m in re.finditer(r'#?\bnumto\(\s*"([^"]+)"\s*,\s*"([^"]+)"', text):
        problems += [f"unknown number key {k!r}" for k in m.groups() if keys and k not in keys]
    for m in re.finditer(r'#?\bjtable\(\s*"([^"]+)"', text):
        if tables and m.group(1) not in tables:
            problems.append(f"unknown table {m.group(1)!r}")
    for m in re.finditer(r'#?\bjchart\(\s*"([^"]+)"', text):
        if charts and m.group(1) not in charts:
            problems.append(f"unknown chart {m.group(1)!r}")
    body = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    body = _strip_balanced(body, "#todo[")
    body = re.sub(r"\$[^$]*\$", "", body)
    body = re.sub(r"`[^`]*`", "", body)
    out = []
    for ln, line in enumerate(body.split("\n"), 1):
        if line.rstrip().endswith("// lint-ok"):
            continue
        line = re.sub(r"//.*$", "", line)
        if re.match(r"\s*#(?:set|show|let|import|bibliography)\b", line):
            continue
        line = re.sub(r'"(?:[^"\\]|\\.)*"', '""', line)
        line = re.sub(r"#[vh]\([^)]*\)", "", line)
        line = LAYOUT_ARG.sub("", line)
        line = re.sub(r"(?<![\w.])v\d+(?:\.\d+)+", "", line)
        line = re.sub(r"@[\w:-]+", "", line)
        for kind, pat in NUMBER_PATTERNS:
            for m in pat.finditer(line):
                problems.append(f"line {ln}: typed {kind} {m.group(0).strip()!r}")
                line = line.replace(m.group(0), " ", 1)
        out.append(line)
    return problems


# ----------------------------------------------------------------------------- command line


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="1.0")
    ap.add_argument("--out", type=Path, default=Path("paper") / NUMBERS_FILE)
    ap.add_argument("--check", action="store_true", help="fail if --out differs from what the result files give now")
    ap.add_argument("--lint", nargs="*", type=Path, metavar="TYPST", help="lint these files (default paper/paper.typ)")
    a = ap.parse_args(argv)
    root = Path(".")
    if a.lint is not None:
        files = a.lint or [Path("paper/paper.typ")]
        have = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {"values": {}, "tables": {}, "charts": {}}
        bad = 0
        for f in files:
            for p in lint_typst(f.read_text(encoding="utf-8"), have["values"], have["tables"], have.get("charts", {})):
                print(f"{f}: {p}")
                bad += 1
        print("lint ok" if not bad else f"{bad} problem(s)")
        return 1 if bad else 0
    data = write(root, a.release)
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if a.check:
        if not a.out.exists() or a.out.read_text(encoding="utf-8") != text:
            print(f"{a.out} is out of date: run `python -m polarity.paper_numbers`")
            return 1
        print(f"{a.out} is up to date ({len(data['values'])} numbers, {len(data['tables'])} tables, {len(data['charts'])} charts)")
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(f"wrote {a.out}: {len(data['values'])} numbers, {len(data['tables'])} tables, {len(data['charts'])} charts, {len(data['sources'])} source files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
