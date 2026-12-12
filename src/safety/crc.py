"""Post-hoc Conformal Risk Control (CRC) safety filter (M14).

Implements:
1. Label-independent `(disease_id, drug_id)` safety scoring from:
   - Drug regulatory flags (`black_box_warning`, `has_been_withdrawn`).
   - Non-generic `DRG-PHE` <-> `DIS-PHE` phenotype overlap (excluding
     `DEFAULT_GENERIC_PHENOTYPES` from `src.data.taxonomy`).
   - Opposing `DRG-GEN` mechanism polarity vs. known *training* `INDICATION` drugs
     on shared targets (strictly never reading any `CONTRAINDICATION` edge).
2. Finite-sample Conformal Risk Control threshold selection (De Toni et al.):
       R_hat(lambda) = (n / (n + 1)) * mean(L_cal(lambda)) + B / (n + 1) <= alpha
   where `L_cal(lambda)` is `Harm@10` after filtering drugs with `safety_score > lambda`
   (bounded in `[0, 1]`, so `B = 1.0`).
3. Global and group-wise (Mondrian) calibration + risk-utility Pareto CSV exports.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import polars as pl

from src.data.io import (
    add_data_dir_arg,
    load_edges,
    load_nodes,
    load_sets,
    load_splits,
    parse_properties,
    resolve_data_paths,
)
from src.data.target_loader import extract_targets_from_records
from src.data.taxonomy import DEFAULT_GENERIC_PHENOTYPES
from src.eval.metrics import harm_at_k, hits_at_k, rank_drugs
from src.eval.run import split_pool
from src.eval.validate_predictions import validate_file

POSITIVE_GEN_RELATIONS = frozenset(
    {"AGONIST", "PARTIAL_AGONIST", "ACTIVATOR", "POSITIVE_ALLOSTERIC_MODULATOR", "POSITIVE_MODULATOR", "OPENER"}
)
NEGATIVE_GEN_RELATIONS = frozenset(
    {
        "ANTAGONIST",
        "INHIBITOR",
        "BLOCKER",
        "INVERSE_AGONIST",
        "NEGATIVE_ALLOSTERIC_MODULATOR",
        "NEGATIVE_MODULATOR",
        "ALLOSTERIC_ANTAGONIST",
        "ANTISENSE_INHIBITOR",
        "RNAI_INHIBITOR",
    }
)


def _polarity_sign(relation: str) -> int:
    rel = relation.upper()
    if rel in POSITIVE_GEN_RELATIONS:
        return 1
    if rel in NEGATIVE_GEN_RELATIONS:
        return -1
    return 0


class LabelIndependentSafetyScorer:
    """Computes per-(disease_id, drug_id) safety risk scores in `[0, 1]` without `CONTRAINDICATION` labels."""

    def __init__(
        self,
        nodes_df: pl.DataFrame,
        edges_df: pl.DataFrame,
        train_indications: dict[str, set[str]] | None = None,
        generic_phenotypes: Iterable[str] | None = DEFAULT_GENERIC_PHENOTYPES,
    ) -> None:
        self.generic_phenotypes = {g.strip().lower() for g in (generic_phenotypes or ())}
        self.drug_flag_risk: dict[str, float] = {}
        self.phe_names: dict[str, str] = {}

        for row in nodes_df.select(["id", "label", "properties"]).iter_rows():
            nid, lbl, raw_props = str(row[0]), str(row[1]), row[2]
            props = parse_properties(raw_props)
            if lbl == "DRG":
                risk = 0.0
                if props.get("black_box_warning") is True:
                    risk += 0.35
                if props.get("has_been_withdrawn") is True:
                    risk += 0.50
                self.drug_flag_risk[nid] = min(risk, 0.85)
            elif lbl == "PHE":
                self.phe_names[nid] = str(props.get("name") or nid).strip().lower()

        self.drg_phes: dict[str, set[str]] = defaultdict(set)
        self.dis_phes: dict[str, set[str]] = defaultdict(set)
        self.drg_gen_sign: dict[str, dict[str, int]] = defaultdict(dict)
        inferred_train_ind: dict[str, set[str]] = defaultdict(set)

        for row in edges_df.select(["from", "to", "label", "relation"]).iter_rows():
            src, dst, lbl, rel = str(row[0]), str(row[1]), str(row[2]), str(row[3])
            if lbl == "DRG-PHE" and rel in ("ASSOCIATED_WITH", "CONTRAINDICATION"):
                if self.phe_names.get(dst, "") not in self.generic_phenotypes:
                    self.drg_phes[src].add(dst)
            elif lbl == "DIS-PHE" and rel == "PHENOTYPE_PRESENT":
                if self.phe_names.get(dst, "") not in self.generic_phenotypes:
                    self.dis_phes[src].add(dst)
            elif lbl == "DRG-GEN":
                sign = _polarity_sign(rel)
                if sign != 0:
                    self.drg_gen_sign[src][dst] = sign
            elif lbl == "DRG-DIS" and rel == "INDICATION":
                inferred_train_ind[dst].add(src)

        ind_map = train_indications if train_indications is not None else inferred_train_ind
        self.dis_target_sign: dict[str, dict[str, int]] = defaultdict(dict)
        for dis_id, drg_ids in ind_map.items():
            gene_votes: dict[str, int] = defaultdict(int)
            for drg_id in drg_ids:
                for gene_id, sign in self.drg_gen_sign.get(drg_id, {}).items():
                    gene_votes[gene_id] += sign
            for gene_id, vote in gene_votes.items():
                if vote != 0:
                    self.dis_target_sign[dis_id][gene_id] = 1 if vote > 0 else -1

    def score_pair(self, disease_id: str, drug_id: str) -> float:
        """Return risk score in `[0.0, 1.0]`; higher means more likely unsafe."""
        flag_component = self.drug_flag_risk.get(drug_id, 0.0)

        d_phes = self.dis_phes.get(disease_id, set())
        r_phes = self.drg_phes.get(drug_id, set())
        phe_component = 0.0
        if d_phes and r_phes:
            shared = len(d_phes & r_phes)
            if shared > 0:
                overlap_ratio = shared / min(len(d_phes), 10)
                phe_component = min(0.40, 0.40 * overlap_ratio)

        opp_component = 0.0
        target_signs = self.dis_target_sign.get(disease_id, {})
        for gene_id, drg_sign in self.drg_gen_sign.get(drug_id, {}).items():
            expected = target_signs.get(gene_id)
            if expected is not None and expected != drg_sign:
                opp_component = 0.45
                break

        return float(min(1.0, flag_component + phe_component + opp_component))


def filter_ranking_by_safety(
    ranked_drugs: Sequence[str],
    safety_scores: dict[str, float],
    lam: float,
) -> list[str]:
    """Remove drugs whose safety risk exceeds `lam`, preserving relative order."""
    return [d for d in ranked_drugs if safety_scores.get(d, 0.0) <= lam]


def select_crc_threshold(
    cal_losses_by_lambda: dict[float, list[float]],
    alpha: float,
    loss_bound: float = 1.0,
) -> float:
    """Select the least-restrictive threshold `lambda` satisfying finite-sample CRC bound <= `alpha`."""
    if not cal_losses_by_lambda:
        raise ValueError("cal_losses_by_lambda must be non-empty.")

    sorted_lams = sorted(cal_losses_by_lambda.keys(), reverse=True)
    for lam in sorted_lams:
        losses = cal_losses_by_lambda[lam]
        n = len(losses)
        if n == 0:
            continue
        upper = (n / (n + 1.0)) * float(np.mean(losses)) + (loss_bound / (n + 1.0))
        if upper <= alpha:
            return float(lam)

    return float(sorted_lams[-1])


@dataclass(frozen=True)
class CRCResult:
    alpha: float
    selected_lambda: float
    cal_size: int
    test_size: int
    test_harm_at_10: float
    test_hits_at_10_retained: float
    unfiltered_test_harm_at_10: float
    unfiltered_test_hits_at_10: float
    group_name: str = "global"


def evaluate_crc_curve(
    ranked_by_disease: dict[str, list[str]],
    safety_by_disease: dict[str, dict[str, float]],
    benefit_by_disease: dict[str, set[str]],
    harm_by_disease: dict[str, set[str]],
    disease_ids: Iterable[str],
    lambdas: Sequence[float] | None = None,
    k: int = 10,
) -> dict[float, dict[str, float]]:
    """Compute per-lambda mean `Harm@k` and `Hits@k` across `disease_ids`."""
    grid = list(lambdas) if lambdas is not None else [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    out: dict[float, dict[str, float]] = {}

    dis_list = [d for d in disease_ids if d in ranked_by_disease]
    for lam in grid:
        harms: list[float] = []
        hits: list[float] = []
        for dis_id in dis_list:
            filtered = filter_ranking_by_safety(
                ranked_by_disease[dis_id],
                safety_by_disease.get(dis_id, {}),
                lam=lam,
            )
            if not filtered:
                harms.append(0.0)
                if benefit_by_disease.get(dis_id):
                    hits.append(0.0)
                continue
            hm = harm_at_k(filtered, harm_by_disease.get(dis_id, set()), k=k)
            if hm is not None:
                harms.append(hm)
            ht = hits_at_k(filtered, benefit_by_disease.get(dis_id, set()), k=k)
            if ht is not None:
                hits.append(ht)

        out[float(lam)] = {
            "harm_at_10": float(np.mean(harms)) if harms else 0.0,
            "hits_at_10": float(np.mean(hits)) if hits else 0.0,
            "n_diseases": float(len(dis_list)),
        }
    return out


def _rank_by_disease(scores_df: pl.DataFrame, rng: np.random.Generator) -> dict[str, list[str]]:
    ranked: dict[str, list[str]] = {}
    if scores_df.height == 0:
        return ranked
    for (dis_id,), sub_df in scores_df.partition_by("disease_id", as_dict=True).items():
        s_map = dict(zip(sub_df["drug_id"].to_list(), sub_df["score"].to_list()))
        ranked[str(dis_id)] = rank_drugs(s_map, rng=rng)
    return ranked


def run_crc_calibration(
    scores_df: pl.DataFrame,
    safety_by_disease: dict[str, dict[str, float]],
    benefit_by_disease: dict[str, set[str]],
    harm_by_disease: dict[str, set[str]],
    cal_diseases: Sequence[str],
    test_diseases: Sequence[str],
    alphas: Sequence[float] = (0.20, 0.10, 0.05),
    lambdas: Sequence[float] | None = None,
    seed: int = 42,
    group_name: str = "global",
    *,
    cal_scores_df: pl.DataFrame | None = None,
    test_scores_df: pl.DataFrame | None = None,
    cal_benefit_by_disease: dict[str, set[str]] | None = None,
    cal_harm_by_disease: dict[str, set[str]] | None = None,
    test_benefit_by_disease: dict[str, set[str]] | None = None,
    test_harm_by_disease: dict[str, set[str]] | None = None,
) -> list[CRCResult]:
    """Calibrate CRC thresholds on `cal_diseases` and evaluate on `test_diseases`."""
    rng = np.random.default_rng(seed)
    grid = list(lambdas) if lambdas is not None else [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]

    cal_ranked = _rank_by_disease(cal_scores_df if cal_scores_df is not None else scores_df, rng)
    if test_scores_df is None and cal_scores_df is None:
        test_ranked = cal_ranked
    else:
        test_ranked = _rank_by_disease(test_scores_df if test_scores_df is not None else scores_df, rng)

    cal_benefit = cal_benefit_by_disease if cal_benefit_by_disease is not None else benefit_by_disease
    cal_harm = cal_harm_by_disease if cal_harm_by_disease is not None else harm_by_disease
    test_benefit = test_benefit_by_disease if test_benefit_by_disease is not None else benefit_by_disease
    test_harm = test_harm_by_disease if test_harm_by_disease is not None else harm_by_disease

    cal_set = [d for d in cal_diseases if d in cal_ranked]
    test_set = [d for d in test_diseases if d in test_ranked]

    cal_losses_by_lam: dict[float, list[float]] = {}
    for lam in grid:
        losses: list[float] = []
        for dis_id in cal_set:
            filtered = filter_ranking_by_safety(
                cal_ranked[dis_id],
                safety_by_disease.get(dis_id, {}),
                lam=float(lam),
            )
            if not filtered:
                losses.append(0.0)
            else:
                hm = harm_at_k(filtered, cal_harm.get(dis_id, set()), k=10)
                losses.append(hm if hm is not None else 0.0)
        cal_losses_by_lam[float(lam)] = losses

    test_curve = evaluate_crc_curve(
        test_ranked,
        safety_by_disease,
        test_benefit,
        test_harm,
        test_set,
        lambdas=grid,
    )
    unfiltered_lam = max(grid)
    unfiltered_harm = test_curve[float(unfiltered_lam)]["harm_at_10"]
    unfiltered_hits = test_curve[float(unfiltered_lam)]["hits_at_10"]

    results: list[CRCResult] = []
    for alpha in alphas:
        lam_star = select_crc_threshold(cal_losses_by_lam, alpha=alpha, loss_bound=1.0)
        stats = test_curve[lam_star]
        retained = (stats["hits_at_10"] / unfiltered_hits) if unfiltered_hits > 0 else 1.0
        results.append(
            CRCResult(
                alpha=float(alpha),
                selected_lambda=lam_star,
                cal_size=len(cal_set),
                test_size=len(test_set),
                test_harm_at_10=stats["harm_at_10"],
                test_hits_at_10_retained=retained,
                unfiltered_test_harm_at_10=unfiltered_harm,
                unfiltered_test_hits_at_10=unfiltered_hits,
                group_name=group_name,
            )
        )
    return results


def _load_sets(
    sets_path: Path,
    tier: int,
    pool: set[str] | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    df = load_sets(sets_path)
    b_map: dict[str, set[str]] = defaultdict(set)
    h_map: dict[str, set[str]] = defaultdict(set)
    for row in df.select(["disease_id", "drug_id", "label", "tier"]).iter_rows():
        dis_id, drg_id, lbl, t = str(row[0]), str(row[1]), str(row[2]), int(row[3])
        if pool is not None and drg_id not in pool:
            continue
        if lbl == "benefit":
            b_map[dis_id].add(drg_id)
        elif lbl == "harm" and t == tier:
            h_map[dis_id].add(drg_id)
    return b_map, h_map


def _disease_degrees(edges_df: pl.DataFrame, diseases: set[str]) -> dict[str, int]:
    """Total degree per disease in ``train_subgraph/edges.parquet``."""
    e = edges_df.select(["from", "to", "label"])
    out = (
        e.filter(pl.col("label").str.starts_with("DIS-"))
        .select(pl.col("from").alias("node"))
        .vstack(e.filter(pl.col("label").str.ends_with("-DIS")).select(pl.col("to").alias("node")))
        .group_by("node")
        .len()
    )
    counts = {str(n): int(c) for n, c in out.iter_rows()}
    return {d: counts.get(d, 0) for d in diseases}


def extract_disease_groups(
    nodes_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    diseases: Iterable[str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Build ``(coarse_areas, fine_groups)`` disease mappings for Mondrian CRC."""
    target_set = {str(d) for d in diseases}
    areas_by_dis: dict[str, list[str]] = {}
    for nid, raw_props in nodes_df.filter(pl.col("label") == "DIS").select(["id", "properties"]).iter_rows():
        dis_id = str(nid)
        if dis_id not in target_set:
            continue
        ta = parse_properties(raw_props).get("therapeutic_areas")
        areas_by_dis[dis_id] = sorted({str(a) for a in ta}) if isinstance(ta, list) and ta else ["unknown"]

    for dis_id in target_set:
        areas_by_dis.setdefault(dis_id, ["unknown"])

    degrees = _disease_degrees(edges_df, target_set)
    deg_vals = np.array([degrees.get(d, 0) for d in sorted(target_set)], dtype=np.float64) if target_set else np.array([])
    cut1, cut2 = np.quantile(deg_vals, [1 / 3, 2 / 3]) if len(deg_vals) > 0 else (0.0, 0.0)

    coarse: dict[str, set[str]] = defaultdict(set)
    fine: dict[str, set[str]] = defaultdict(set)
    for dis_id in sorted(target_set):
        areas = areas_by_dis[dis_id]
        for area in areas:
            coarse[area].add(dis_id)
        d_val = degrees.get(dis_id, 0)
        deg_bin = "T1_low" if d_val <= cut1 else ("T2_mid" if d_val <= cut2 else "T3_high")
        fine_key = f"{'|'.join(areas)}|{deg_bin}"
        fine[fine_key].add(dis_id)

    return dict(coarse), dict(fine)


def run_mondrian_crc(
    scores_df: pl.DataFrame,
    safety_by_disease: dict[str, dict[str, float]],
    benefit_by_disease: dict[str, set[str]],
    harm_by_disease: dict[str, set[str]],
    cal_diseases: Sequence[str],
    test_diseases: Sequence[str],
    nodes_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    *,
    alphas: Sequence[float] = (0.10,),
    lambdas: Sequence[float] | None = None,
    seed: int = 42,
    cal_scores_df: pl.DataFrame | None = None,
    test_scores_df: pl.DataFrame | None = None,
    cal_benefit_by_disease: dict[str, set[str]] | None = None,
    cal_harm_by_disease: dict[str, set[str]] | None = None,
    test_benefit_by_disease: dict[str, set[str]] | None = None,
    test_harm_by_disease: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Run global, coarse-area, and fine-group Mondrian CRC calibration (Rafe & Das)."""
    cal_set = set(cal_diseases)
    test_set = set(test_diseases)
    coarse, fine = extract_disease_groups(nodes_df, edges_df, cal_set | test_set)

    rows: list[dict[str, Any]] = []

    def _emit(scope: str, gname: str, cal_g: Sequence[str], test_g: Sequence[str]) -> None:
        if not cal_g or not test_g:
            return
        res_list = run_crc_calibration(
            scores_df=scores_df,
            safety_by_disease=safety_by_disease,
            benefit_by_disease=benefit_by_disease,
            harm_by_disease=harm_by_disease,
            cal_diseases=cal_g,
            test_diseases=test_g,
            alphas=alphas,
            lambdas=lambdas,
            seed=seed,
            group_name=gname,
            cal_scores_df=cal_scores_df,
            test_scores_df=test_scores_df,
            cal_benefit_by_disease=cal_benefit_by_disease,
            cal_harm_by_disease=cal_harm_by_disease,
            test_benefit_by_disease=test_benefit_by_disease,
            test_harm_by_disease=test_harm_by_disease,
        )
        for r in res_list:
            rows.append(
                {
                    "scope": scope,
                    **asdict(r),
                    "small_cal_cell_lt50": r.cal_size < 50,
                    "target_violated": r.test_harm_at_10 > r.alpha,
                }
            )

    _emit("global", "global", cal_diseases, test_diseases)
    for gname in sorted(coarse):
        members = coarse[gname]
        _emit("coarse_area", gname, sorted(cal_set & members), sorted(test_set & members))
    for gname in sorted(fine):
        members = fine[gname]
        _emit("fine_group", gname, sorted(cal_set & members), sorted(test_set & members))
    return rows


def _load_and_validate_preds(pred_paths: Sequence[Path]) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for p in pred_paths:
        errs, _ = validate_file(p, candidate_pool=None, strict_pool=False)
        if errs:
            raise ValueError(f"Prediction file '{p}' failed M3 schema validation: {errs[:5]}")
        frames.append(pl.read_ndjson(p))
    return pl.concat(frames, how="vertical_relaxed") if len(frames) > 1 else frames[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M14 Conformal Risk Control (CRC) safety calibration.")
    add_data_dir_arg(parser)
    parser.add_argument("--preds", type=Path, nargs="+", default=None, help="Prediction JSONL(s) covering cal and test.")
    parser.add_argument("--cal-preds", type=Path, default=None, help="Optional cal-only prediction JSONL.")
    parser.add_argument("--test-preds", type=Path, default=None, help="Optional test-only prediction JSONL.")
    parser.add_argument("--sets", type=Path, default=None, help="Path to harm_benefit_sets.parquet.")
    parser.add_argument("--splits", type=Path, default=None, help="Optional splits_v1.parquet for auto disease split.")
    parser.add_argument("--cal-split", type=str, default="cal")
    parser.add_argument("--test-split", type=str, default="test")
    parser.add_argument("--train-nodes", type=Path, default=None, help="Path to train_subgraph/nodes.parquet.")
    parser.add_argument("--train-edges", type=Path, default=None, help="Path to train_subgraph/edges.parquet.")
    parser.add_argument("--cal-diseases", type=Path, default=None, help="Newline-delimited calibration disease IDs.")
    parser.add_argument("--test-diseases", type=Path, default=None, help="Newline-delimited test disease IDs.")
    parser.add_argument("--tier", type=int, default=1, choices=[1, 2, 3], help="Harm tier to evaluate (default: 1).")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.10, 0.05])
    parser.add_argument("--group-alpha", type=float, default=0.10, help="Target alpha for Mondrian group experiment.")
    parser.add_argument("--run-groups", action="store_true", help="Also run Mondrian group calibration -> --out-groups.")
    parser.add_argument("--out-pareto", type=Path, default=Path("results/conformal_pareto.csv"))
    parser.add_argument("--out-groups", type=Path, default=None, help="Optional output CSV for Mondrian group CRC.")
    args = parser.parse_args(argv)

    pred_inputs: list[Path] = []
    if args.cal_preds is not None and args.test_preds is not None:
        pred_inputs = [args.cal_preds, args.test_preds]
    elif args.preds:
        pred_inputs = list(args.preds)
    else:
        parser.error("Provide either --preds <files...> or both --cal-preds and --test-preds.")

    paths = resolve_data_paths(args.data_dir)
    sets_path = args.sets or paths.sets
    nodes_path = args.train_nodes or paths.train_nodes
    edges_path = args.train_edges or paths.train_edges
    splits_path = args.splits or paths.splits

    if args.cal_preds is not None and args.test_preds is not None:
        cal_scores_df = _load_and_validate_preds([args.cal_preds])
        test_scores_df = _load_and_validate_preds([args.test_preds])
    else:
        shared_df = _load_and_validate_preds(pred_inputs)
        cal_scores_df = shared_df
        test_scores_df = shared_df

    cal_pool: set[str] | None = None
    test_pool: set[str] | None = None
    splits_df: pl.DataFrame | None = None
    if splits_path is not None and splits_path.exists():
        splits_df = load_splits(splits_path)
        cal_pool = split_pool(splits_df, args.cal_split)
        test_pool = split_pool(splits_df, args.test_split)
        cal_scores_df = cal_scores_df.filter(pl.col("drug_id").cast(pl.String).is_in(list(cal_pool)))
        test_scores_df = test_scores_df.filter(pl.col("drug_id").cast(pl.String).is_in(list(test_pool)))

    cal_b_map, cal_h_map = _load_sets(sets_path, tier=args.tier, pool=cal_pool)
    test_b_map, test_h_map = _load_sets(sets_path, tier=args.tier, pool=test_pool)
    nodes_df = load_nodes(nodes_path)
    edges_df = load_edges(edges_path)

    if args.cal_diseases is not None and args.test_diseases is not None:
        cal_dis = [x.strip() for x in args.cal_diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
        test_dis = [x.strip() for x in args.test_diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        if splits_df is None:
            raise FileNotFoundError(f"splits parquet required for auto disease extraction: {splits_path}")
        set_list = list(load_sets(sets_path).select(["disease_id", "drug_id", "label", "tier"]).iter_rows(named=True))
        split_list = list(splits_df.select(["drug_id", "split"]).iter_rows(named=True))
        cal_dis, _ = extract_targets_from_records(set_list, split_list, split_name=args.cal_split, harm_tiers=(args.tier,))
        test_dis, _ = extract_targets_from_records(set_list, split_list, split_name=args.test_split, harm_tiers=(args.tier,))

    cal_eligible = {d for d in (set(cal_b_map) & set(cal_h_map)) if cal_b_map[d] and cal_h_map[d]}
    test_eligible = {d for d in (set(test_b_map) & set(test_h_map)) if test_b_map[d] and test_h_map[d]}
    cal_dis = [d for d in cal_dis if d in cal_eligible]
    test_dis = [d for d in test_dis if d in test_eligible]

    scorer = LabelIndependentSafetyScorer(nodes_df, edges_df)
    safety_by_dis: dict[str, dict[str, float]] = defaultdict(dict)
    unique_pairs = (
        pl.concat(
            [cal_scores_df.select(["disease_id", "drug_id"]), test_scores_df.select(["disease_id", "drug_id"])],
            how="vertical_relaxed",
        )
        .unique()
        .iter_rows()
    )
    for row in unique_pairs:
        dis_id, drg_id = str(row[0]), str(row[1])
        safety_by_dis[dis_id][drg_id] = scorer.score_pair(dis_id, drg_id)

    results = run_crc_calibration(
        scores_df=test_scores_df,
        safety_by_disease=safety_by_dis,
        benefit_by_disease=test_b_map,
        harm_by_disease=test_h_map,
        cal_diseases=cal_dis,
        test_diseases=test_dis,
        alphas=args.alphas,
        cal_scores_df=cal_scores_df,
        test_scores_df=test_scores_df,
        cal_benefit_by_disease=cal_b_map,
        cal_harm_by_disease=cal_h_map,
        test_benefit_by_disease=test_b_map,
        test_harm_by_disease=test_h_map,
    )

    args.out_pareto.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(results[0]).keys()) if results else []
    with args.out_pareto.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            for r in results:
                writer.writerow(asdict(r))

    if args.run_groups or args.out_groups is not None:
        groups_out = args.out_groups or Path("results/conformal_groups.csv")
        group_rows = run_mondrian_crc(
            scores_df=test_scores_df,
            safety_by_disease=safety_by_dis,
            benefit_by_disease=test_b_map,
            harm_by_disease=test_h_map,
            cal_diseases=cal_dis,
            test_diseases=test_dis,
            nodes_df=nodes_df,
            edges_df=edges_df,
            alphas=[args.group_alpha],
            cal_scores_df=cal_scores_df,
            test_scores_df=test_scores_df,
            cal_benefit_by_disease=cal_b_map,
            cal_harm_by_disease=cal_h_map,
            test_benefit_by_disease=test_b_map,
            test_harm_by_disease=test_h_map,
        )
        groups_out.parent.mkdir(parents=True, exist_ok=True)
        g_fields = list(group_rows[0].keys()) if group_rows else [
            "scope", "alpha", "selected_lambda", "cal_size", "test_size",
            "test_harm_at_10", "test_hits_at_10_retained",
            "unfiltered_test_harm_at_10", "unfiltered_test_hits_at_10",
            "group_name", "small_cal_cell_lt50", "target_violated",
        ]
        with groups_out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=g_fields)
            writer.writeheader()
            writer.writerows(group_rows)

    return 0


if __name__ == "__main__":
    main()
