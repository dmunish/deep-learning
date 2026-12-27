"""Experiment grids for M2.2 (heads), M2.3 (negative-sampling paradox) and M2.4 (proposed loss).

Compute discipline (plan Track 2): screen **everything** at Stage 1 (1 seed, RotatE,
``cold_drug_tanimoto``); promote only the Pareto-frontier cells to Stage 2 (3-5 seeds, plus
ComplEx). Every cell is stored under ``out_dir/<cell>_s<seed>/`` with ``result.json``; a cell whose
``result.json`` exists is skipped, and an interrupted cell resumes from ``last.pt``. A Colab
session that dies therefore costs at most one epoch.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from polarity.core import arms
from polarity.eval.predictions import write_predictions_jsonl
from polarity.eval import stats
from polarity.experiments import prospective as P
from polarity.models import checkpoints
from polarity.models.kge import diagnostics as D
from polarity.models.kge.data import GraphData, load_graph
from polarity.models.kge.sampling import NegConfig
from polarity.models.kge.trainer import TrainConfig, Trainer, summarize_for_json, with_

ALPHAS = (0.05, 0.15, 0.25, 0.50)
Cell = tuple[str, TrainConfig]


# ----------------------------------------------------------------------------- grid definitions


def neg_sampling_grid(base: TrainConfig) -> list[Cell]:
    """Stage-1 negative-sampling-paradox grid (M2.3)."""
    cells: list[Cell] = [
        ("uniform_joint", with_(base, stream_mode="joint", neg_strategy="uniform")),
        ("uniform_decoupled", with_(base, stream_mode="decoupled", neg_strategy="uniform")),
        # (b) Phase 1 anchor: alpha=0.5 applied globally (one mixed batch) vs inside L_IND only
        ("anchor_global_a0.50", with_(base, stream_mode="joint", neg_strategy="contra", neg_alpha=0.5, neg_resample="dynamic")),
        ("anchor_indonly_a0.50", with_(base, stream_mode="decoupled", neg_strategy="contra", neg_alpha=0.5, neg_resample="dynamic")),
    ]
    # (c) mixed hard-negative fraction x static/dynamic x scope
    for a in ALPHAS:
        for rs in ("static", "dynamic"):
            for mode, tag in (("joint", "global"), ("decoupled", "indonly")):
                cells.append((f"contra_{tag}_{rs}_a{a:.2f}",
                              with_(base, stream_mode=mode, neg_strategy="contra", neg_alpha=a, neg_resample=rs)))
    # (d) degree-based hard negatives (Comic), (e) PU-style selective sampling
    for a in ALPHAS:
        cells.append((f"degree_indonly_a{a:.2f}", with_(base, stream_mode="decoupled", neg_strategy="degree", neg_alpha=a)))
        cells.append((f"pu_indonly_a{a:.2f}", with_(base, stream_mode="decoupled", neg_strategy="pu", neg_alpha=a)))
    return _dedupe(cells)


def proposed_grid(base: TrainConfig) -> list[Cell]:
    """M2.4: decoupled relation-balanced loss with a curriculum alpha(t) inside ``L_IND`` only."""
    cells: list[Cell] = []
    for a in (0.15, 0.25, 0.50):
        for lam in (0.5, 1.0):
            cells.append((
                f"proposed_a{a:.2f}_lc{lam:g}",
                with_(base, stream_mode="decoupled", lambda_contra=lam, neg_strategy="contra", neg_alpha=a,
                      neg_schedule="curriculum", neg_resample="dynamic"),
            ))
    return cells


def head_ablation_cells(base: TrainConfig, splits: Sequence[str] | None = None,
                        kinds: Sequence[str] | None = None) -> list[tuple[str, str, TrainConfig]]:
    """(cell name, split, config) for each KGE family on each split; all three heads are scored from one model.

    The splits and families are the settled choices in ``config/training.yaml`` (``arms``), unless given.
    """
    out = []
    for split in splits if splits is not None else arms.splits():
        for kind in kinds if kinds is not None else arms.kge_models():
            out.append((f"heads_{kind}_{split}", split, with_(base, model=kind, stream_mode="decoupled", neg_strategy="uniform")))
    return out


def _dedupe(cells: list[Cell]) -> list[Cell]:
    seen, out = set(), []
    for name, cfg in cells:
        key = json.dumps(cfg.to_dict(), sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append((name, cfg))
    return out


# ----------------------------------------------------------------------------- running


SHORTCUT_KEYS = ("sc_matched_degree", "sc_matched_n_contra", "sc_matched_n_ind", "sc_gap_degree", "sc_gap_n_contra", "sc_gap_n_ind", "sc_within_drug")


def _flat(res: Mapping[str, Any], name: str, seed: int, part: str = "test") -> dict[str, Any]:
    m = res["metrics"][part]
    cfg = res["config"]
    return {
        "cell": name, "seed": seed, "model": cfg["model"], "head": cfg["head"],
        "stream_mode": cfg["stream_mode"], "strategy": cfg["neg"]["strategy"], "alpha": cfg["neg"]["alpha"],
        "schedule": cfg["neg"]["schedule"], "resample": cfg["neg"]["resample"],
        "lambda_contra": cfg["lambda_contra"], "partition": part, "best_epoch": res["best"]["epoch"],
        "epochs_run": res["epochs_run"], "seconds": round(res["seconds"], 1),
        **{k: m.get(k) for k in ("hits_at_10", "mrr", "polarity_auroc", "matched_pair_acc", "harm_at_10",
                                  "ordinal_harm_penalty_at_10", "disease_coverage", "drug_coverage",
                                  *SHORTCUT_KEYS)},
    }


def run_cell(
    graph: GraphData,
    name: str,
    cfg: TrainConfig,
    out_dir: Path,
    *,
    heads: Sequence[str] | None = None,
    temporal: "P.TemporalSet | None" = None,
    keep_checkpoints: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run (or resume, or skip) one cell and persist everything under ``out_dir/<name>_s<seed>/``.

    The cell's outputs are complete when it returns: metrics, predictions, and (when ``temporal`` is given) the
    temporal-test scores of the model it just trained. Weights are removed unless ``keep_checkpoints="best"``.
    """
    cell_dir = out_dir / f"{name}_s{cfg.seed}"
    done = cell_dir / "result.json"
    if done.exists():
        log(f"[skip] {cell_dir.name}")
        return json.loads(done.read_text(encoding="utf-8"))
    tr = Trainer(graph, cfg, cell_dir / "ckpt")
    resumed = tr.load_checkpoint()
    log(f"[{'resume' if resumed else 'start'}] {cell_dir.name}")
    res = tr.fit(on_epoch=lambda r: log(f"  epoch {r['epoch']:>3}  loss {r['loss']:.4f}  "
                                         f"hits {r.get('val_hits_at_10', float('nan')):.3f}  "
                                         f"auroc {r.get('val_polarity_auroc', float('nan')):.3f}"))
    if heads:
        res["heads"] = tr.evaluate_heads(tuple(heads))
    for part in ("cal", "test"):
        write_predictions_jsonl(
            ({"disease_id": d, "drug_id": u, "score": s, "model_name": f"{name}_s{cfg.seed}",
              "split_id": f"{graph.split_name}_{part}"} for d, row in res["scores"][part].items() for u, s in row.items()),
            cell_dir / f"preds_{part}.jsonl.gz",
        )
    if temporal is not None:
        from polarity.models.kge.trainer import score_partition

        P.write_temporal(cell_dir, f"{name}_s{cfg.seed}", temporal,
                         score_partition(tr.model, graph, P.query_eval_set(temporal.queries), cfg.head, device=cfg.device))
    # the model is about to be deleted: keep what the diagnostic plots (X7) need from it
    (cell_dir / D.DIAGNOSTICS_FILE).write_text(
        json.dumps(D.collect(tr.model, graph, tr.ev["test"], res["scores"]["test"]), indent=1), encoding="utf-8")
    summary = summarize_for_json(res)
    summary["heads"] = res.get("heads")
    summary["split"] = graph.split_name
    write_history_csv(res["history"], cell_dir / "history.csv")
    done.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    checkpoints.apply_policy(cell_dir / "ckpt", keep_checkpoints)  # only after result.json: last.pt makes an interrupted run resumable
    return summary


def write_history_csv(history: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in history for k in r}, key=lambda k: (k != "epoch", k))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(history)


def run_grid(
    bench_dir: Path | str,
    split_name: str,
    cells: Iterable[Cell],
    out_dir: Path | str,
    *,
    seeds: Sequence[int] = (42,),
    temporal: "P.TemporalSet | None" = None,
    keep_checkpoints: str | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    graph = load_graph(bench_dir, split_name)
    out_dir = Path(out_dir)
    rows, cal_rows = [], []
    for name, cfg in cells:
        for seed in seeds:
            res = run_cell(graph, name, replace(cfg, seed=seed), out_dir, temporal=temporal,
                           keep_checkpoints=keep_checkpoints, log=log)
            rows.append(_flat(res, name, seed))
            cal_rows.append(_flat(res, name, seed, part="cal"))
    write_table(rows, out_dir / "grid_results.csv")
    write_table(cal_rows, out_dir / "grid_results_cal.csv")  # model selection uses cal, never test
    return rows


def rebuild_tables(stage_dir: Path | str) -> list[dict[str, Any]]:
    """Write ``grid_results.csv`` and ``grid_results_cal.csv`` again from the ``<cell>_s<seed>/result.json`` files in ``stage_dir``.

    A grid run on several machines, one cell each, leaves one table per machine and none for the whole. The run folders are the
    record and the tables are a view of them; rows come out in grid order, then by seed, as a single machine would write them.
    """
    stage_dir = Path(stage_dir)
    base = TrainConfig()
    order = {name: i for i, (name, _) in enumerate(neg_sampling_grid(base) + proposed_grid(base))}
    found = []
    for rf in stage_dir.glob("*/result.json"):
        name, _, seed = rf.parent.name.rpartition("_s")
        found.append((order.get(name, len(order)), name, int(seed), rf))
    rows, cal_rows = [], []
    for _, name, seed, rf in sorted(found):
        res = json.loads(rf.read_text(encoding="utf-8"))
        rows.append(_flat(res, name, seed))
        cal_rows.append(_flat(res, name, seed, part="cal"))
    write_table(rows, stage_dir / "grid_results.csv")
    write_table(cal_rows, stage_dir / "grid_results_cal.csv")
    return rows


HEAD_NAMES = ("ind", "diff", "dual")
HEAD_METRICS = ("hits_at_10", "mrr", "polarity_auroc", "matched_pair_acc")


def head_rows(res: Mapping[str, Any], name: str, split: str, model: str) -> list[dict[str, Any]]:
    """The rows of ``heads_results.csv`` for one run: one per scoring head, test metrics."""
    return [{"cell": name, "split": split, "model": model, "head": head, **{k: per_part["test"].get(k) for k in HEAD_METRICS}}
            for head, per_part in (res.get("heads") or {}).items()]


def rebuild_head_table(out_dir: Path | str) -> list[dict[str, Any]]:
    """Write ``heads_results.csv`` again from the ``heads_<model>_<split>_s<seed>/result.json`` files in ``out_dir``.

    The heads ablation run one cell per machine leaves a table per machine; the run folders are the record, rows come out in
    the order the ablation lists its cells, as a single machine would write them.
    """
    out_dir = Path(out_dir)
    order = {name: i for i, (name, _, _) in enumerate(head_ablation_cells(TrainConfig()))}
    found = []
    for rf in out_dir.glob("heads_*/result.json"):
        name, _, seed = rf.parent.name.rpartition("_s")
        found.append((order.get(name, len(order)), name, int(seed), rf))
    rows: list[dict[str, Any]] = []
    for _, name, _seed, rf in sorted(found):
        res = json.loads(rf.read_text(encoding="utf-8"))
        rows += head_rows(res, name, res["split"], res["config"]["model"])
    write_table(rows, out_dir / "heads_results.csv")
    return rows


def write_table(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- Stage-1 -> Stage-2


def pareto_front(rows: Sequence[Mapping[str, Any]], x: str = "hits_at_10", y: str = "polarity_auroc") -> list[Mapping[str, Any]]:
    """Non-dominated rows maximising both ``x`` and ``y`` (selection uses *validation* rows)."""
    pts = [r for r in rows if r.get(x) is not None and r.get(y) is not None]
    front = [
        r for r in pts
        if not any(o[x] >= r[x] and o[y] >= r[y] and (o[x] > r[x] or o[y] > r[y]) for o in pts)
    ]
    return sorted(front, key=lambda r: -r[x])


def promote(stage1_dir: Path | str, k: int = 4) -> list[str]:
    """Names of the Stage-1 cells to rerun with multiple seeds: Pareto front on *validation* metrics,
    topped up to ``k`` by validation ``hits + auroc``."""
    rows = []
    for rf in sorted(Path(stage1_dir).glob("*/result.json")):
        res = json.loads(rf.read_text(encoding="utf-8"))
        v = res["metrics"]["val"]
        if v.get("hits_at_10") is None or v.get("polarity_auroc") is None:
            continue
        name = rf.parent.name.rsplit("_s", 1)[0]
        rows.append({"cell": name, "hits_at_10": v["hits_at_10"], "polarity_auroc": v["polarity_auroc"]})
    chosen = [r["cell"] for r in pareto_front(rows)]
    rest = sorted((r for r in rows if r["cell"] not in chosen), key=lambda r: -(r["hits_at_10"] + r["polarity_auroc"]))
    ordered = chosen + [r["cell"] for r in rest]
    return ordered[: max(k, len(chosen))]


def aggregate_seeds(rows: Sequence[Mapping[str, Any]], metrics: Sequence[str] = ("hits_at_10", "polarity_auroc", "matched_pair_acc", "harm_at_10", *SHORTCUT_KEYS)) -> list[dict[str, Any]]:
    """Across-seed mean +/- SD per cell (training randomness only; no bootstrap over seeds)."""
    by: dict[str, dict[int, Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["cell"], {})[int(r["seed"])] = r
    out = []
    for cell, seeds in sorted(by.items()):
        row: dict[str, Any] = {"cell": cell, "n_seeds": len(seeds)}
        for m in metrics:
            vals = {s: r[m] for s, r in seeds.items() if r.get(m) is not None}
            if vals:
                ss = stats.seed_summary(vals)
                row[f"{m}_mean"], row[f"{m}_sd"] = ss["mean"], ss["sd"]
        out.append(row)
    return out
