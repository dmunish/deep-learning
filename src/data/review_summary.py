"""Summarize Person A's M4c clinical validation and M7 matched-pair review CSVs.

Deterministic aggregation CLI so Person A only needs to fill CSV ``verdict``
cells (or can bypass/replace this output directly in ``docs/validation_summary.md``).
Never fabricates verdicts or mutates upstream clinical sheets.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

TIER_NAMES: dict[str, str] = {
    "0": "tier_0_benefit",
    "1": "tier_1_contraindication",
    "2": "tier_2_safety_flag",
    "3": "tier_3_phenocopy",
}

STRATUM_MIN_TARGETS: dict[str, int] = {
    "2": 2,
    "3-4": 3,
    "5+": 5,
}

VERDICT_ALIASES: dict[str, str] = {
    "": "",
    "correct": "correct",
    "ok": "correct",
    "yes": "correct",
    "valid": "correct",
    "true": "correct",
    "1": "correct",
    "wrong": "wrong",
    "bad": "wrong",
    "no": "wrong",
    "invalid": "wrong",
    "false": "wrong",
    "0": "wrong",
    "ambiguous": "ambiguous",
    "unsure": "ambiguous",
    "uncertain": "ambiguous",
}


def normalize_clinical_verdict(raw: str | None) -> str:
    """Normalize clinical review verdicts into `correct`, `wrong`, `ambiguous`, or blank."""
    key = (raw or "").strip().lower()
    if key not in VERDICT_ALIASES:
        raise ValueError(
            f"Unsupported verdict {raw!r}; expected correct/ok/yes, wrong/bad/no, ambiguous/unsure, or blank."
        )
    return VERDICT_ALIASES[key]


def _summarize_verdict_rows(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    counts = {"correct": 0, "wrong": 0, "ambiguous": 0, "pending": 0}
    for row in rows:
        v = normalize_clinical_verdict(row.get("verdict"))
        counts[v or "pending"] += 1

    clear_decided = counts["correct"] + counts["wrong"]
    reviewed = clear_decided + counts["ambiguous"]
    return {
        "total": len(rows),
        "reviewed": reviewed,
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "ambiguous": counts["ambiguous"],
        "pending": counts["pending"],
        "precision_excl_ambiguous": round(counts["correct"] / clear_decided, 4) if clear_decided else None,
        "precision_strict": round(counts["correct"] / reviewed, 4) if reviewed else None,
    }


def _read_csv_dicts(path: Path, required_columns: Sequence[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not set(required_columns).issubset(reader.fieldnames):
            raise ValueError(f"CSV {path} missing required columns {list(required_columns)}; got {reader.fieldnames}")
        return [{k: str(v or "") for k, v in row.items()} for row in reader]


def summarize_m4c_validation(
    csv_path: Path,
    *,
    min_tier2_precision: float = 0.70,
    tier3_promote_threshold: float = 0.60,
) -> dict[str, Any]:
    """Compute M4c precision per tier and per Tier 2 shared-target stratum (`2`, `3-4`, `5+`)."""
    rows = _read_csv_dicts(csv_path, ("disease_id", "drug_id", "tier", "verdict"))
    by_tier: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_stratum: dict[str, list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        tier_key = TIER_NAMES.get(row["tier"].strip(), row["tier"].strip())
        by_tier[tier_key].append(row)
        stratum = row.get("stratum", "").strip()
        if row["tier"].strip() == "2" and stratum:
            by_stratum[stratum].append(row)

    tier_summary = {k: _summarize_verdict_rows(v) for k, v in sorted(by_tier.items())}
    ordered_strata = [s for s in ("2", "3-4", "5+") if s in by_stratum] + sorted(
        s for s in by_stratum if s not in STRATUM_MIN_TARGETS
    )
    stratum_summary = {s: _summarize_verdict_rows(by_stratum[s]) for s in ordered_strata}

    # Recommend the lowest Tier 2 shared-target cutoff whose precision meets min_tier2_precision.
    recommended_cutoff: int | None = None
    for s in ("2", "3-4", "5+"):
        stats = stratum_summary.get(s)
        prec = stats["precision_excl_ambiguous"] if stats else None
        if prec is not None and prec >= min_tier2_precision:
            recommended_cutoff = STRATUM_MIN_TARGETS[s]
            break

    t3 = tier_summary.get("tier_3_phenocopy")
    t3_prec = t3["precision_excl_ambiguous"] if t3 else None
    t3_decision = (
        "pending"
        if t3_prec is None
        else ("eligible_for_promotion" if t3_prec >= tier3_promote_threshold else "keep_appendix_only")
    )

    return {
        "source_csv": str(csv_path),
        "overall": _summarize_verdict_rows(rows),
        "by_tier": tier_summary,
        "tier2_by_stratum": stratum_summary,
        "dec_009_min_tier2_precision": min_tier2_precision,
        "dec_009_recommended_min_shared_targets": recommended_cutoff,
        "tier3_promote_threshold": tier3_promote_threshold,
        "tier3_recommendation": t3_decision,
    }


def summarize_m7_matched_pairs(csv_path: Path) -> dict[str, Any]:
    """Compute M7 30-pair review counts and precision overall and by `match_level`."""
    rows = _read_csv_dicts(csv_path, ("disease_id", "benefit_drug_id", "harm_drug_id", "match_level", "verdict"))
    by_level: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        lvl = row["match_level"].strip() or "unknown"
        by_level[lvl].append(row)

    return {
        "source_csv": str(csv_path),
        "overall": _summarize_verdict_rows(rows),
        "by_match_level": {k: _summarize_verdict_rows(v) for k, v in sorted(by_level.items())},
    }


def _fmt_pct(val: float | None) -> str:
    return "pending" if val is None else f"{val * 100:.1f}%"


def format_validation_summary_md(
    m4c_summary: Mapping[str, Any] | None = None,
    m7_summary: Mapping[str, Any] | None = None,
) -> str:
    """Render a clean Markdown report from M4c and/or M7 review summaries."""
    lines: list[str] = ["# Clinical Validation & Review Summary", ""]

    if m4c_summary is not None:
        lines.extend(
            [
                "## M4c Benefit / Harm Set Validation",
                "",
                "| Group | Total | Reviewed | Correct | Wrong | Ambiguous | Pending | Precision (excl. ambig.) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, stats in m4c_summary["by_tier"].items():
            lines.append(
                f"| {name} | {stats['total']} | {stats['reviewed']} | {stats['correct']} | "
                f"{stats['wrong']} | {stats['ambiguous']} | {stats['pending']} | "
                f"{_fmt_pct(stats['precision_excl_ambiguous'])} |"
            )
        lines.extend(
            [
                "",
                "### Tier 2 Shared-Target Strata (`DEC-009`)",
                "",
                "| Stratum | Total | Reviewed | Correct | Wrong | Ambiguous | Precision (excl. ambig.) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, stats in m4c_summary["tier2_by_stratum"].items():
            lines.append(
                f"| {name} | {stats['total']} | {stats['reviewed']} | {stats['correct']} | "
                f"{stats['wrong']} | {stats['ambiguous']} | {_fmt_pct(stats['precision_excl_ambiguous'])} |"
            )
        rec = m4c_summary["dec_009_recommended_min_shared_targets"]
        t3_rec = m4c_summary["tier3_recommendation"]
        lines.extend(
            [
                "",
                f"- **DEC-009 recommended `min_shared_targets` (>= {m4c_summary['dec_009_min_tier2_precision']:.0%}):** `{rec}`",
                f"- **Tier 3 disposition (threshold >= {m4c_summary['tier3_promote_threshold']:.0%}):** `{t3_rec}`",
                "",
            ]
        )

    if m7_summary is not None:
        lines.extend(
            [
                "## M7 Matched-Pair Review (`DEC-006`)",
                "",
                "| Group | Total | Reviewed | Correct | Wrong | Ambiguous | Pending | Precision (excl. ambig.) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        ov = m7_summary["overall"]
        lines.append(
            f"| overall | {ov['total']} | {ov['reviewed']} | {ov['correct']} | "
            f"{ov['wrong']} | {ov['ambiguous']} | {ov['pending']} | {_fmt_pct(ov['precision_excl_ambiguous'])} |"
        )
        for lvl, stats in m7_summary["by_match_level"].items():
            lines.append(
                f"| match_level={lvl} | {stats['total']} | {stats['reviewed']} | {stats['correct']} | "
                f"{stats['wrong']} | {stats['ambiguous']} | {stats['pending']} | "
                f"{_fmt_pct(stats['precision_excl_ambiguous'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize A's M4c validation and M7 review CSVs.")
    parser.add_argument("--m4c-csv", type=Path, default=None, help="Populated validation_sample_for_A.csv / validation_sheet.csv")
    parser.add_argument("--m7-csv", type=Path, default=None, help="Populated matched_pairs_review_for_A.csv")
    parser.add_argument("--min-tier2-precision", type=float, default=0.70)
    parser.add_argument("--tier3-promote-threshold", type=float, default=0.60)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    if args.m4c_csv is None and args.m7_csv is None:
        parser.error("Provide at least one of --m4c-csv or --m7-csv.")

    payload: dict[str, Any] = {}
    m4c_res = (
        summarize_m4c_validation(
            args.m4c_csv,
            min_tier2_precision=args.min_tier2_precision,
            tier3_promote_threshold=args.tier3_promote_threshold,
        )
        if args.m4c_csv is not None
        else None
    )
    m7_res = summarize_m7_matched_pairs(args.m7_csv) if args.m7_csv is not None else None

    if m4c_res is not None:
        payload["m4c"] = m4c_res
    if m7_res is not None:
        payload["m7"] = m7_res

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = format_validation_summary_md(m4c_res, m7_res)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
