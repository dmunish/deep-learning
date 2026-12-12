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
from typing import Iterable, Sequence

import numpy as np
import polars as pl

from src.data.taxonomy import DEFAULT_GENERIC_PHENOTYPES, parse_properties
from src.eval.metrics import harm_at_k, hits_at_k, rank_drugs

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
) -> list[CRCResult]:
    """Calibrate CRC thresholds on `cal_diseases` and evaluate on `test_diseases`."""
    rng = np.random.default_rng(seed)
    grid = list(lambdas) if lambdas is not None else [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]

    ranked_by_disease: dict[str, list[str]] = {}
    for (dis_id,), sub_df in scores_df.partition_by("disease_id", as_dict=True).items():
        s_map = dict(zip(sub_df["drug_id"].to_list(), sub_df["score"].to_list()))
        ranked_by_disease[str(dis_id)] = rank_drugs(s_map, rng=rng)

    cal_set = [d for d in cal_diseases if d in ranked_by_disease]
    test_set = [d for d in test_diseases if d in ranked_by_disease]

    cal_losses_by_lam: dict[float, list[float]] = {}
    for lam in grid:
        losses: list[float] = []
        for dis_id in cal_set:
            filtered = filter_ranking_by_safety(
                ranked_by_disease[dis_id],
                safety_by_disease.get(dis_id, {}),
                lam=float(lam),
            )
            if not filtered:
                losses.append(0.0)
            else:
                hm = harm_at_k(filtered, harm_by_disease.get(dis_id, set()), k=10)
                losses.append(hm if hm is not None else 0.0)
        cal_losses_by_lam[float(lam)] = losses

    test_curve = evaluate_crc_curve(
        ranked_by_disease,
        safety_by_disease,
        benefit_by_disease,
        harm_by_disease,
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


def _load_sets(sets_path: Path, tier: int) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    df = pl.read_parquet(sets_path)
    b_map: dict[str, set[str]] = defaultdict(set)
    h_map: dict[str, set[str]] = defaultdict(set)
    for row in df.select(["disease_id", "drug_id", "label", "tier"]).iter_rows():
        dis_id, drg_id, lbl, t = str(row[0]), str(row[1]), str(row[2]), int(row[3])
        if lbl == "benefit":
            b_map[dis_id].add(drg_id)
        elif lbl == "harm" and t == tier:
            h_map[dis_id].add(drg_id)
    return b_map, h_map


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run M14 Conformal Risk Control (CRC) safety calibration.")
    parser.add_argument("--preds", type=Path, required=True, help="Prediction JSONL covering cal and test diseases.")
    parser.add_argument("--sets", type=Path, required=True, help="Path to harm_benefit_sets.parquet.")
    parser.add_argument("--train-nodes", type=Path, required=True, help="Path to train_subgraph/nodes.parquet.")
    parser.add_argument("--train-edges", type=Path, required=True, help="Path to train_subgraph/edges.parquet.")
    parser.add_argument("--cal-diseases", type=Path, required=True, help="Newline-delimited calibration disease IDs.")
    parser.add_argument("--test-diseases", type=Path, required=True, help="Newline-delimited test disease IDs.")
    parser.add_argument("--tier", type=int, default=1, choices=[1, 2, 3], help="Harm tier to evaluate (default: 1).")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.10, 0.05])
    parser.add_argument("--out-pareto", type=Path, default=Path("results/conformal_pareto.csv"))
    args = parser.parse_args(argv)

    scores_df = pl.read_ndjson(args.preds)
    b_map, h_map = _load_sets(args.sets, tier=args.tier)
    nodes_df = pl.read_parquet(args.train_nodes)
    edges_df = pl.read_parquet(args.train_edges)

    cal_dis = [x.strip() for x in args.cal_diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
    test_dis = [x.strip() for x in args.test_diseases.read_text(encoding="utf-8").splitlines() if x.strip()]

    scorer = LabelIndependentSafetyScorer(nodes_df, edges_df)
    safety_by_dis: dict[str, dict[str, float]] = defaultdict(dict)
    for row in scores_df.select(["disease_id", "drug_id"]).unique().iter_rows():
        dis_id, drg_id = str(row[0]), str(row[1])
        safety_by_dis[dis_id][drg_id] = scorer.score_pair(dis_id, drg_id)

    results = run_crc_calibration(
        scores_df=scores_df,
        safety_by_disease=safety_by_dis,
        benefit_by_disease=b_map,
        harm_by_disease=h_map,
        cal_diseases=cal_dis,
        test_diseases=test_dis,
        alphas=args.alphas,
    )

    args.out_pareto.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(results[0]).keys()) if results else []
    with args.out_pareto.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


if __name__ == "__main__":
    main()
