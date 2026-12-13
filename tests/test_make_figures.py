"""Unit tests for parameterized `src.eval.make_figures` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from src.eval.make_figures import LABEL, build_parser, main as make_figures_main, table


def test_make_figures_table_and_parser(tmp_path: Path) -> None:
    csv_path = tmp_path / "eval.csv"
    pl.DataFrame(
        [
            {
                "model": "degree_prior",
                "tier": "tier_1",
                "breakdown": "overall",
                "group": "all",
                "scope": "normalized_recovery",
                "metric": "hits_at_10",
                "mean": 0.031,
                "ci_lo": 0.020,
                "ci_hi": 0.047,
            }
        ]
    ).write_csv(csv_path)
    parsed = table(csv_path)
    assert parsed[("degree_prior", "hits_at_10")] == (0.031, 0.020, 0.047)
    args = build_parser().parse_args(["--results-dir", str(tmp_path)])
    assert args.results_dir == tmp_path


def test_make_figures_cli_dynamic_epochs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    res_dir = tmp_path / "results"
    kge_dir = res_dir / "kge"
    kge_dir.mkdir(parents=True)

    rows = []
    for model in LABEL:
        for metric, val in [
            ("hits_at_10", 0.08),
            ("polarity_auroc", 0.55),
            ("harm_at_10", 0.04),
            ("matched_pair_acc", 0.56),
        ]:
            rows.append(
                {
                    "model": model,
                    "tier": "tier_1",
                    "breakdown": "overall",
                    "group": "all",
                    "scope": "normalized_recovery",
                    "metric": metric,
                    "mean": val,
                    "ci_lo": val - 0.01,
                    "ci_hi": val + 0.01,
                }
            )
    pl.DataFrame(rows).write_csv(res_dir / "eval_all_tier1.csv")
    pl.DataFrame(rows).write_csv(res_dir / "eval_all_tier1_no_flagged.csv")

    # Intentionally non-20 epoch length to verify dynamic plotting
    (kge_dir / "kge_curves_typed.json").write_text(json.dumps({"42": [1.0, 0.8, 0.6, 0.5, 0.4]}), encoding="utf-8")

    out_dir = tmp_path / "figs"
    rc = make_figures_main(["--results-dir", str(res_dir), "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "fig_hits_vs_polarity.png").is_file()
    assert (out_dir / "fig_harm_and_matched_acc.png").is_file()
    assert (out_dir / "fig_kge_loss.png").is_file()
    assert (res_dir / "dec015_with_without.md").is_file()
