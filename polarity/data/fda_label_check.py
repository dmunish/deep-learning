"""D9: does the drug's current US label state the harm? The rule is fixed in ``docs/label_validity.md`` (second check).

    python -m polarity.data.fda_label_check [--bench data/releases/1.0] [--out results/1.0/label_audit]

Needs ``sidekick_conflicts.csv`` from ``python -m polarity.data.label_audit`` in the output folder, and network access to the
openFDA drug-label data the first time (one request per drug; only the drug's name is sent). Fetched text is cached in
``data/external/raw/openfda/`` so a rerun reads the same text; ``--offline`` refuses to touch the network.

Reads the same FDA text SIDEKICK and DrugCentral came from: it widens their coverage, it is not a second opinion. Nothing here
changes a label, and a pair the label does not state is not shown to be wrong.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core import paths, provenance
from polarity.core.taxonomy import parse_properties
from polarity.data import label_audit
from polarity.models.llm.masking import desalted

# --- the rule (docs/label_validity.md, "Second check"); tests/test_fda_label_check.py keeps the two in step
SEED = 42
N_ABS, N_REL = 300, 150
N_CONTROLS = 3
KEEP_LABELS = 5
FETCH_LIMIT = 25
API = "https://api.fda.gov/drug/label.json"
PRODUCT_TYPE = "HUMAN PRESCRIPTION DRUG"
STRICT_SECTIONS = ("contraindications",)
LENIENT_SECTIONS = ("contraindications", "boxed_warning", "warnings", "warnings_and_cautions")
GENERIC_WORDS = frozenset({"disease", "disorder", "syndrome", "condition", "cancer", "neoplasm", "infection", "injury",
                           "abnormality", "symptom", "sign"})
MIN_PHRASE_CHARS = 4
STATUSES = ("stated_strict", "stated_lenient_only", "not_stated", "no_us_label")
GROUPS = ("conflict", "contraindication_abs", "contraindication_rel")
Fetcher = Callable[[str], "dict[str, Any] | None"]


# ----------------------------------------------------------------------------- text and phrases


def normalize(text: str) -> str:
    """Lower case, letters and digits only, one space between words, a trailing plural "s" removed from words over three letters."""
    words = re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split()
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)


_GENERIC_NORMALIZED = frozenset(normalize(w) for w in GENERIC_WORDS)


def usable(phrase: str) -> bool:
    """A normalised phrase counts if it has at least four characters and is not made only of generic words."""
    return len(phrase) >= MIN_PHRASE_CHARS and not set(phrase.split()) <= _GENERIC_NORMALIZED


def contains(text: str, phrase: str) -> bool:
    """Whole words, next to each other, in order (both already normalised)."""
    return f" {phrase} " in f" {text} "


class DiseasePhrases:
    """Strict and lenient phrase sets of a disease, from the OptimusKG disease record and one step of the hierarchy."""

    def __init__(self, nodes: pl.DataFrame, neighbours: Mapping[str, set[str]]) -> None:
        self._props = {str(i): p for i, p in nodes.filter(pl.col("label") == "DIS").select("id", "properties").iter_rows()}
        self._nb, self._cache = neighbours, {}

    def _record(self, disease: str, fields: Sequence[str]) -> set[str]:
        props = parse_properties(self._props.get(disease))
        out: set[str] = set()
        for f in fields:
            v = props.get(f)
            out.update([v] if isinstance(v, str) else [x for x in (v or []) if isinstance(x, str)])
        return {n for n in map(normalize, out) if usable(n)}

    def name(self, disease: str) -> str:
        return str(parse_properties(self._props.get(disease)).get("name") or disease)

    def phrases(self, disease: str) -> tuple[set[str], set[str]]:
        if disease not in self._cache:
            strict = self._record(disease, ("name", "exact_synonyms"))
            lenient = strict | self._record(disease, ("related_synonyms", "narrow_synonyms", "broad_synonyms"))
            for other in self._nb.get(disease, set()):
                lenient |= self._record(other, ("name", "exact_synonyms"))
            self._cache[disease] = (strict, lenient)
        return self._cache[disease]


# ----------------------------------------------------------------------------- labels from openFDA


def http_get(url: str, retries: int = 8) -> dict[str, Any] | None:
    """One openFDA request; ``None`` when there is no match (HTTP 404), a retry with back-off on rate limits and server errors."""
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "polarity-label-check"})
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - a fixed https endpoint
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code in (429, 500, 502, 503, 504) and k < retries - 1:
                time.sleep(min(2 ** (k + 1), 30))
                continue
            raise
        except (OSError, http.client.HTTPException, json.JSONDecodeError):  # the connection dropped or the body was cut short: wait, retry
            if k < retries - 1:
                time.sleep(min(2 ** (k + 1), 30))
                continue
            raise
    return None


def _field(rec: Mapping[str, Any], key: str) -> str:
    v = rec.get(key)
    return " ".join(v) if isinstance(v, list) else (v if isinstance(v, str) else "")


def select_labels(drug_name: str, results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Prescription labels with exactly one substance, equal to the drug (salt words removed); the newest ``KEEP_LABELS``."""
    want = desalted(drug_name).lower()
    kept = []
    for rec in results:
        of = rec.get("openfda") or {}
        subs = {desalted(s).lower() for s in of.get("substance_name") or []}
        if PRODUCT_TYPE in (of.get("product_type") or []) and subs == {want}:
            kept.append({"set_id": rec.get("set_id"), "effective_time": str(rec.get("effective_time") or ""),
                         "sections": {s: _field(rec, s) for s in LENIENT_SECTIONS}})
    kept.sort(key=lambda r: (r["effective_time"], str(r["set_id"])), reverse=True)
    return kept[:KEEP_LABELS]


def _cache_file(cache_dir: Path, name: str) -> Path:
    return cache_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", name.lower()) + ".json.gz")


def fetch_drug(name: str, cache_dir: Path, fetch: Fetcher = http_get, *, offline: bool = False, pause: float = 0.3) -> dict[str, Any]:
    """The kept labels of one drug, from the cache or from openFDA (and then cached)."""
    f = _cache_file(cache_dir, name)
    if f.exists():
        return json.loads(gzip.decompress(f.read_bytes()).decode("utf-8"))
    if offline:
        raise FileNotFoundError(f"--offline, but {name!r} is not in the cache {cache_dir}")
    rec: dict[str, Any] = {"drug": name, "fetched": date.today().isoformat(), "labels": [], "n_returned": 0}
    term = desalted(name).strip()
    if term and not term.upper().startswith("CHEMBL"):
        url = f"{API}?search=" + urllib.parse.quote(f'openfda.substance_name:"{term}"', safe=':"') + f"&sort=effective_time:desc&limit={FETCH_LIMIT}"
        data = fetch(url)
        results = (data or {}).get("results") or []
        rec |= {"n_returned": len(results), "labels": select_labels(name, results)}
        time.sleep(pause)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_bytes(gzip.compress(json.dumps(rec).encode("utf-8")))
    return rec


def pooled_text(rec: Mapping[str, Any]) -> dict[str, str]:
    """Normalised text of each section, pooled over the kept labels."""
    return {s: normalize(" ".join(lab["sections"].get(s, "") for lab in rec["labels"])) for s in LENIENT_SECTIONS}


# ----------------------------------------------------------------------------- the check


def check(text: Mapping[str, str] | None, strict: set[str], lenient: set[str]) -> dict[str, str]:
    """Status of one (drug, disease): ``text`` is the drug's pooled section text, ``None`` when no label was kept."""
    if text is None:
        return {"status": "no_us_label", "section": "", "phrase": ""}
    for p in sorted(strict):
        if any(contains(text[s], p) for s in STRICT_SECTIONS):
            return {"status": "stated_strict", "section": STRICT_SECTIONS[0], "phrase": p}
    for p in sorted(lenient):
        for s in LENIENT_SECTIONS:
            if contains(text[s], p):
                return {"status": "stated_lenient_only", "section": s, "phrase": p}
    return {"status": "not_stated", "section": "", "phrase": ""}


def sample_pairs(labels: pl.DataFrame, conflicts: pl.DataFrame, *, seed: int = SEED, n_abs: int = N_ABS, n_rel: int = N_REL) -> pl.DataFrame:
    """The three groups of the rule; a pair belongs to the first group that claims it. Deterministic for a given release."""
    rng = np.random.default_rng(seed)
    taken = set(conflicts.select("drug_id", "disease_id").iter_rows())
    rows = [("conflict", d, x) for d, x in sorted(taken)]
    for tier, n in (("contraindication_abs", n_abs), ("contraindication_rel", n_rel)):
        pool = sorted(p for p in labels.filter(pl.col("tier") == tier).select("drug_id", "disease_id").iter_rows() if p not in taken)
        idx = sorted(rng.choice(len(pool), size=min(n, len(pool)), replace=False).tolist()) if pool else []
        rows += [(tier, *pool[i]) for i in idx]
        taken |= {pool[i] for i in idx}
    return pl.DataFrame(rows, schema=["group", "drug_id", "disease_id"], orient="row")


def sample_controls(sample: pl.DataFrame, labels: pl.DataFrame, *, k: int = N_CONTROLS, seed: int = SEED) -> pl.DataFrame:
    """For each sampled pair, ``k`` diseases drawn at random for the same drug, from the diseases of any contraindication_abs
    pair, excluding every disease the release pairs with that drug in any tier."""
    rng = np.random.default_rng([seed, 1])
    universe = sorted(labels.filter(pl.col("tier") == "contraindication_abs")["disease_id"].unique().to_list())
    used: dict[str, set[str]] = defaultdict(set)
    for d, x in labels.select("drug_id", "disease_id").iter_rows():
        used[d].add(x)
    candidates: dict[str, list[str]] = {}
    rows = []
    for g, d, _ in sample.iter_rows():
        pool = candidates.setdefault(d, [x for x in universe if x not in used[d]])
        picks = rng.choice(len(pool), size=min(k, len(pool)), replace=False).tolist() if pool else []  # fewer than k only if the pool is
        rows += [(g, d, pool[i]) for i in picks]
    return pl.DataFrame(rows, schema=["group", "drug_id", "disease_id"], orient="row")


def rates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Strict and lenient rates among pairs whose drug has a label, with Wilson intervals; pairs without a label are counted."""
    counts = {s: sum(r["status"] == s for r in rows) for s in STATUSES}
    n = len(rows) - counts["no_us_label"]
    return {"pairs": len(rows), "counts": counts,
            "strict": label_audit._rate(counts["stated_strict"], n),
            "lenient": label_audit._rate(counts["stated_strict"] + counts["stated_lenient_only"], n)}


def run(bench: Path, subgraph_dir: Path, out_dir: Path, cache_dir: Path, *, fetch: Fetcher = http_get, offline: bool = False,
        pause: float = 0.3, n_abs: int = N_ABS, n_rel: int = N_REL, seed: int = SEED, progress: bool = False, workers: int = 4) -> dict[str, Any]:
    labels = pl.read_parquet(Path(bench) / "labels_safety.parquet")
    nodes = pl.read_parquet(Path(subgraph_dir) / "nodes.parquet")
    edges = pl.read_parquet(Path(subgraph_dir) / "edges.parquet")
    cf = Path(out_dir) / "sidekick_conflicts.csv"
    if not cf.exists():
        raise FileNotFoundError(f"{cf} is missing: run `python -m polarity.data.label_audit` first")
    conflicts = pl.read_csv(cf)
    sample = sample_pairs(labels, conflicts, seed=seed, n_abs=n_abs, n_rel=n_rel)
    controls = sample_controls(sample, labels, seed=seed)
    dis = DiseasePhrases(nodes, label_audit.disease_neighbours(edges))
    drug_name = {str(i): str(parse_properties(p).get("name") or i) for i, p in nodes.filter(pl.col("label") == "DRG").select("id", "properties").iter_rows()}

    drugs = sorted(set(sample["drug_id"]))
    records: dict[str, dict[str, Any]] = {}
    # a few requests at a time: each one waits mostly on the network, and every drug is cached the moment it arrives
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {d: pool.submit(fetch_drug, drug_name.get(d, d), cache_dir, fetch, offline=offline, pause=pause) for d in drugs}
        for n, d in enumerate(drugs, 1):
            records[d] = futures[d].result()
            if progress and n % 25 == 0:
                print(f"  {n}/{len(drugs)} drugs", flush=True)
    texts = {d: (pooled_text(r) if r["labels"] else None) for d, r in records.items()}

    out_rows: list[dict[str, Any]] = []
    for kind, frame in (("pair", sample), ("control", controls)):
        for g, d, x in frame.iter_rows():
            strict, lenient = dis.phrases(x)
            out_rows.append({"kind": kind, "group": g, "drug_id": d, "drug_name": drug_name.get(d, d), "disease_id": x,
                             "disease_name": dis.name(x), **check(texts[d], strict, lenient), "n_labels": len(records[d]["labels"])})
    table = pl.DataFrame(out_rows)
    by = {k: table.filter(pl.col("kind") == k).to_dicts() for k in ("pair", "control")}
    res: dict[str, Any] = {
        "rule_doc": "docs/label_validity.md", "matching_rule_sha256": label_audit.rule_sha256(), "seed": seed,
        "sample": {g: int((sample["group"] == g).sum()) for g in GROUPS}, "controls_per_pair": N_CONTROLS,
        "pairs": {"all": rates(by["pair"]), **{g: rates([r for r in by["pair"] if r["group"] == g]) for g in GROUPS}},
        "controls": {"all": rates(by["control"]), **{g: rates([r for r in by["control"] if r["group"] == g]) for g in GROUPS}},
        "drugs": {"looked_up": len(drugs), "with_label": sum(bool(r["labels"]) for r in records.values()),
                  "without_label": sum(not r["labels"] for r in records.values()),
                  "no_us_label": [drug_name.get(d, d) for d in drugs if not records[d]["labels"]]},
        "labels_used": {drug_name.get(d, d): [{"set_id": lab["set_id"], "effective_time": lab["effective_time"]} for lab in r["labels"]]
                        for d, r in sorted(records.items())},
        "fetched": sorted({r["fetched"] for r in records.values()}),
        "reading": "every rate is a lower bound; a pair the label does not state is not shown to be wrong; read a pair rate only "
                   "next to the control rate",
    }
    out_dir = Path(out_dir)
    table.write_csv(out_dir / "fda_label_check_pairs.csv")
    (out_dir / "fda_label_check.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--subgraph-dir", type=Path, default=paths.subgraph_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "label_audit")
    ap.add_argument("--cache", type=Path, default=paths.external_dir() / "raw" / "openfda")
    ap.add_argument("--offline", action="store_true", help="read only the cache; fail if a drug is not in it")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.data.fda_label_check", seed=SEED, n_abs=N_ABS, n_rel=N_REL)
    res = run(a.bench, a.subgraph_dir, a.out, a.cache, offline=a.offline, progress=True)
    print(json.dumps({k: res[k] for k in ("sample", "pairs", "controls", "drugs")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
