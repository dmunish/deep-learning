"""Datasheet for the benchmark (M1.7), generated from ``manifest.json`` so it cannot drift.

    python -m polarity.data.datasheet --bench data/releases/pilot --out docs/datasheet.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from polarity.core import paths
from polarity.core.schemas import BENCHMARK_VERSION


def known_gaps(m: dict[str, Any]) -> list[str]:
    """Gaps that depend on how *this* build was produced, plus the standing ones."""
    gaps = [
        "Unlabelled (drug, disease) pairs are `unknown`, never verified-safe; absence of a harm label is not evidence of safety.",
        "`withdrawn` and `warning_boxed` are drug-level facts. They become (drug, disease) pairs only through target overlap "
        "with the disease's benefit drugs (`flag_propagation=target_overlap`, DEC-017), so they mark 'plausible but unsafe' "
        "candidates, not documented disease-specific contraindications. Report headline results with and without them.",
        "DrugCentral contraindications (the source of OptimusKG's own) are flattened (no severity or sub-population context), "
        "so a conditional contraindication is stored as a plain one.",
        "339 OptimusKG pairs carry both an INDICATION and a CONTRAINDICATION assertion (DEC-005); these and any pair that is an "
        "indication plus a headline harm tier are `dual_polarity_overlap` and excluded from every evaluation denominator.",
        "Clinical validation of the labels by an expert has not been done (DEC-016); labels are database assertions.",
        "Structure-less drugs (biologics, mixtures) cannot be fingerprinted: they are forced into `train` for the Tanimoto and UMAP "
        "splits and never appear as held-out cold-start drugs there.",
        "`double_cold` keeps only pairs whose drug and disease partitions agree; its held-out sets are small.",
    ]
    ls = m.get("label_sources", {})
    on, report = set(ls.get("enabled") or []), ls.get("external_report", {})
    if "sidekick" in on:
        r = report.get("sidekick.csv", {})
        share = f"{r['mapped'] / r['input_rows']:.0%}" if r.get("input_rows") else "part"
        gaps.append(f"SIDEKICK (FDA-label contraindications, independent of OptimusKG) fills `contraindication_rel`, for evaluation only "
                    f"(DEC-031, DEC-035). {share} of its rows link to graph ids, so it is a partial tier: a pair missing from it says nothing.")
    if "chembl_withdrawn" in on:
        gaps.append("The ChEMBL withdrawn list adds drug-level flags to the `withdrawn` tier. It contains nearly all of OptimusKG's own "
                    "flags, so it extends the tier rather than confirming it (DEC-035).")
    if "atc" in on:
        gaps.append("ATC codes exist for only part of the drugs; drugs without a code are grouped by their main target in "
                    "`split_cold_drug_target_atc`, so that split mixes the two grouping keys (DEC-035).")
    ext = ls.get("external", [])
    if not ext:
        gaps.append("No external safety table (SIDEKICK / DrugCentral / WITHDRAWN / SIDER 4) was supplied for this build: "
                    "labels come from OptimusKG alone, and `contraindication_rel` is empty.")
    if any("drugcentral" in str(f).lower() for f in ext):
        gaps.append("Every OptimusKG `CONTRAINDICATION` edge is itself sourced from DrugCentral (DEC-024), so DrugCentral-derived "
                    "`contraindication_rel` rows are same-source additions (pairs OptimusKG's mapping missed), not independent evidence.")
    if not m.get("label_sources", {}).get("atc_available"):
        gaps.append("No ATC table was supplied: `split_cold_drug_target_atc` groups drugs by *primary pharmacological target* "
                    "instead of ATC level 2 (reported as `grouping_source` in the manifest).")
    if m.get("split_report", {}).get("cold_drug_umap", {}).get("method") == "svd_fallback":
        gaps.append("`umap-learn` was not installed: `split_cold_drug_umap` clusters a truncated-SVD embedding of the fingerprints "
                    "instead of a UMAP embedding. Install `umap-learn` and rebuild to follow the plan literally.")
    for name, info in m.get("matching", {}).items():
        if info.get("fallbacks"):
            gaps.append(f"Matching for `{name}` relaxed its calipers ({'; '.join(info['fallbacks'])}).")
        if not info.get("yield_ok", True):
            gaps.append(f"Matching for `{name}` yielded only {info.get('n_test_pairs')} test pairs, below the minimum.")
    return gaps


def render(m: dict[str, Any]) -> str:
    tiers = m.get("tier_counts", {})
    lines = [
        f"# Datasheet - Benchmark {m.get('version', BENCHMARK_VERSION)}",
        "",
        "Generated from `manifest.json`; regenerate after every rebuild.",
        "",
        "## Motivation",
        "Audit whether drug-repurposing models separate treatments from harmful drugs, and under which "
        "split regime the answer changes. Base graph: OptimusKG v3.2 (frozen).",
        "",
        "## Composition",
        f"- Drugs: {m.get('n_drugs')} ({m.get('n_drugs_with_structure')} with a parsable structure).",
        f"- Target vocabulary (genes): {m.get('n_target_vocab')}.",
        "- Labelled (drug, disease) pairs by tier: " + ", ".join(f"`{k}` {v:,}" for k, v in sorted(tiers.items())) + ".",
        "",
        "## Splits (pairs per partition)",
        "| split | train | val | cal | test | excluded |",
        "|---|---|---|---|---|---|",
    ]
    for name, rep in m.get("split_report", {}).items():
        pc = rep.get("pair_counts", {})
        lines.append(f"| `{name}` | " + " | ".join(f"{pc.get(p, 0):,}" for p in ("train", "val", "cal", "test", "excluded")) + " |")
    lines += ["", "Largest connected-component / group fraction of drugs (must be < 0.25):", ""]
    for name, rep in m.get("split_report", {}).items():
        if "max_component_fraction" in rep:
            lines.append(f"- `{name}`: {rep['max_component_fraction']:.3f}")
    lines += ["", "## Matched pairs", "| split | test pairs | degree caliper | target-count caliper | fallbacks |", "|---|---|---|---|---|"]
    for name, info in m.get("matching", {}).items():
        c = info.get("caliper_used", {})
        lines.append(f"| `{name}` | {info.get('n_test_pairs')} | {c.get('degree')} | {c.get('target_count')} | {len(info.get('fallbacks', []))} |")
    lines += ["", "## Leakage checks", ""]
    for k, v in sorted(m.get("leakage", {}).items()):
        lines.append(f"- {'PASS' if v.get('pass') else 'FAIL'} `{k}` ({v.get('detail')})")
    lines += ["", "## Label sources", f"- OptimusKG: {m.get('label_sources', {}).get('optimuskg')}",
              f"- External tables used: {m.get('label_sources', {}).get('external') or 'none'}", "", "## Known gaps and cautions"]
    lines += [f"- {g}" for g in known_gaps(m)]
    lines += ["", "## Files and hashes"] + [f"- `{f}`: {v['rows']:,} rows, sha256 `{v['sha256'][:16]}...`" for f, v in m.get("files", {}).items()]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", default=str(paths.release_dir()))
    ap.add_argument("--out", default="docs/datasheet.md")
    a = ap.parse_args(argv)
    m = json.loads((Path(a.bench) / "manifest.json").read_text(encoding="utf-8"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(render(m), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
