"""Deep-model temporal test, end to end on a tiny CPU benchmark: each run scores the queries itself (no checkpoint
needed later) and the collector reads those scores back."""

import gzip
import json
import math

import polars as pl
import pytest

from polarity.data.mock import build_mock_benchmark
from polarity.experiments import prospective as P
from polarity.experiments import prospective_models as PM
from polarity.models import checkpoints, twotower
from polarity.models.kge import grid
from polarity.models.kge.data import load_graph
from polarity.models.kge.trainer import TrainConfig, with_


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("pm_mock")
    build_mock_benchmark(d)
    return d


@pytest.fixture()
def temporal(bench, monkeypatch):
    from polarity.eval.shortcut import covariates_from_bench

    labels = pl.read_parquet(bench / "labels_safety.parquet")
    harm = labels.filter(pl.col("tier").is_in(["contraindication_abs", "withdrawn", "warning_boxed"])).head(12)
    cov = covariates_from_bench(bench, "warm")
    q = P.build_queries(harm.select("drug_id", "disease_id", "tier"), labels.head(0), cov, n_controls=3, seed=0)
    assert q.height > 0
    ts = P.TemporalSet("warm", q, cov, {"n_queries": q.height})
    monkeypatch.setattr(P, "load_temporal", lambda *a, **k: ts)  # the real one needs the Open Targets snapshots
    return ts


def _cfg():
    return with_(TrainConfig(dim=8, epochs=1, batch_bg=64, device="cpu", max_steps_per_epoch=2, eval_every=1), model="rotate")


def test_a_kge_run_scores_the_temporal_queries_itself_and_drops_its_weights(bench, temporal, tmp_path):
    summary = grid.run_cell(load_graph(bench, "warm"), "k", _cfg(), tmp_path, temporal=temporal, keep_checkpoints="none")
    cell = tmp_path / "k_s42"
    assert P.TEMPORAL_PREDS.endswith(".gz") and (cell / P.TEMPORAL_PREDS).exists() and not (cell / P.LEGACY_TEMPORAL_PREDS).exists()
    with gzip.open(cell / P.TEMPORAL_PREDS, "rt", encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh]
    assert rows and all(r["split_id"] == "warm_temporal" and isinstance(r["score"], float) for r in rows)
    info = json.loads((cell / P.TEMPORAL_INFO).read_text())
    assert info["queries_sha256"] == temporal.signature and info["split"] == "warm"
    assert summary["split"] == "warm" and not (cell / "ckpt").exists()


def test_keep_best_retains_only_best_weights(bench, temporal, tmp_path):
    grid.run_cell(load_graph(bench, "warm"), "k", _cfg(), tmp_path, temporal=temporal, keep_checkpoints="best")
    assert [p.name for p in (tmp_path / "k_s42" / "ckpt").iterdir()] == ["best.pt"]


def test_a_run_without_temporal_scoring_writes_no_temporal_files(bench, tmp_path):
    grid.run_cell(load_graph(bench, "warm"), "k", _cfg(), tmp_path, temporal=None)
    assert not (tmp_path / "k_s42" / P.TEMPORAL_PREDS).exists()


def test_collector_pools_kge_and_twotower_runs_and_compares_with_priors(bench, temporal, tmp_path):
    grid.run_cell(load_graph(bench, "warm"), "k", _cfg(), tmp_path / "kge", temporal=temporal)
    tt = tmp_path / "tt"
    assert twotower.main(["train", "--bench", str(bench), "--split", "warm", "--variant", "decoupled", "--epochs", "1",
                          "--max-steps", "2", "--out", str(tt), "--keep-checkpoints", "best"]) == 0
    cell_tt = tt / "decoupled_warm_s42"
    assert (cell_tt / P.TEMPORAL_PREDS).exists() and [p.name for p in (cell_tt / "ckpt").iterdir()] == ["best.pt"]
    out = tmp_path / "out"
    assert PM.main(["--cells", str(tmp_path / "kge" / "k_s42"), str(cell_tt), "--bench", str(bench), "--out", str(out)]) == 0
    res = json.loads((out / "temporal_warm.json").read_text())["results"]
    assert {"k_s42", "decoupled_warm_s42", "degree_prior", "contra_count_prior"} <= set(res)
    assert res["k_s42"]["n_scored"] > 0 and res["decoupled_warm_s42"]["n_scored"] > 0
    assert json.loads((out / "provenance.json").read_text())["runs"][0]["command"].endswith("prospective_models")


def test_collector_refuses_scores_made_on_different_queries(bench, temporal, tmp_path):
    grid.run_cell(load_graph(bench, "warm"), "k", _cfg(), tmp_path, temporal=temporal)
    info_file = tmp_path / "k_s42" / P.TEMPORAL_INFO
    info = json.loads(info_file.read_text())
    info["queries_sha256"] = "0" * 64
    info_file.write_text(json.dumps(info))
    with pytest.raises(SystemExit, match="different temporal queries"):
        PM.collect([tmp_path / "k_s42"], bench)


def test_collector_refuses_a_run_that_has_no_temporal_scores(bench, tmp_path):
    grid.run_cell(load_graph(bench, "warm"), "k", _cfg(), tmp_path, temporal=None)
    with pytest.raises(SystemExit, match="no temporal scores"):
        PM.collect([tmp_path / "k_s42"], bench)


def test_load_temporal_is_off_when_disabled_and_loud_when_snapshots_are_missing(bench, tmp_path):
    assert P.load_temporal(bench, "warm", enabled=False) is None
    with pytest.raises(FileNotFoundError, match="hub fetch ot"):
        P.load_temporal(bench, "warm", ot_dir=tmp_path, enabled=True)


def test_checkpoint_policy(tmp_path):
    d = tmp_path / "ckpt"
    (d / "pareto").mkdir(parents=True)
    for f in ("best.pt", "last.pt", "pareto/epoch_0001.pt"):
        (d / f).write_bytes(b"x")
    checkpoints.apply_policy(d, "best")
    assert sorted(p.name for p in d.iterdir()) == ["best.pt"]
    checkpoints.apply_policy(d, "none")
    assert not d.exists()
    checkpoints.apply_policy(d, "none")  # absent folder is fine
    with pytest.raises(ValueError):
        checkpoints.apply_policy(d, "all")


def test_the_collector_still_reads_a_run_made_before_the_scores_were_compressed(bench, temporal, tmp_path):
    grid.run_cell(load_graph(bench, "warm"), "k", _cfg(), tmp_path / "kge", temporal=temporal)
    cell = tmp_path / "kge" / "k_s42"
    gz = cell / P.TEMPORAL_PREDS
    (cell / P.LEGACY_TEMPORAL_PREDS).write_bytes(gzip.decompress(gz.read_bytes()))  # the old, plain file
    new_style = PM.collect([cell], bench)
    gz.unlink()
    assert P.temporal_preds(cell) == cell / P.LEGACY_TEMPORAL_PREDS
    assert _same(PM.collect([cell], bench), new_style)  # the same numbers from either form


def _same(a, b, tol=1e-9):
    """Equal nested results; floats to a tolerance (the last digit of a mean may depend on summation order) and NaN equal to NaN."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    return a == b
