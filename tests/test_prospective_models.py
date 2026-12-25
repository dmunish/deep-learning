"""The deep-model scoring path of the prospective test, exercised end-to-end on a tiny CPU benchmark."""

import json

import polars as pl
import pytest

from polarity.experiments import prospective as P
from polarity.experiments import prospective_models as PM
from polarity.models import twotower
from polarity.models.kge import grid
from polarity.models.kge.data import load_graph
from polarity.models.kge.trainer import TrainConfig, with_
from polarity.data.mock import build_mock_benchmark


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("pm_mock")
    build_mock_benchmark(d)
    return d


def _queries(bench):
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    harm = labels.filter(pl.col("tier").is_in(["contraindication_abs", "withdrawn", "warning_boxed"])).head(12)
    from polarity.eval.shortcut import covariates_from_bench

    cov = covariates_from_bench(bench, "warm")
    delta = harm.select("drug_id", "disease_id", "tier")
    return P.build_queries(delta, labels.head(0), cov, n_controls=3, seed=0), cov


def test_kge_and_twotower_scoring_paths(bench, tmp_path):
    q, cov = _queries(bench)
    assert q.height > 0
    cfg = with_(TrainConfig(dim=8, epochs=1, batch_bg=64, device="cpu", max_steps_per_epoch=2, eval_every=1), model="rotate")
    cell = tmp_path / "k"
    grid.run_cell(load_graph(bench, "warm"), "k", cfg, tmp_path)
    cell = tmp_path / "k_s42"
    sc = PM.score_queries_kge(cell, bench, "warm", q)
    assert sc and all(isinstance(v, float) for row in sc.values() for v in row.values())
    assert P.evaluate_with_priors(q, {"kge": sc}, cov)["kge"]["n_scored"] > 0

    tt = tmp_path / "tt"
    assert twotower.main(["train", "--bench", str(bench), "--split", "warm", "--variant", "decoupled", "--epochs", "1",
                          "--max-steps", "2", "--out", str(tt)]) == 0
    sc2 = PM.score_queries_twotower(tt / "decoupled_warm_s42", bench, "warm", q)
    assert sc2 and P.evaluate_prospective(q, sc2, cov)["n_scored"] > 0
    assert json.loads((cell / "result.json").read_text())["config"]["neg"]["strategy"]
