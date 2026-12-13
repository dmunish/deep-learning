"""Same-support comparison of every model on the matched pairs (M12).

Models cover different drugs (LLM probe: only the drugs of the matched pairs; KGE 58% of the pool;
TxGNN 48%). Here every model is scored on exactly the same (disease, benefit drug, harm drug)
pairs: pairs where *all* models scored the disease and both drugs. Metric: matched-pair accuracy
(benefit drug scores higher; a tie counts 0.5), averaged over diseases, with a disease bootstrap
95% interval. A paired bootstrap difference against the chosen reference model is also reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, load_matched_pairs, load_splits, split_pool
from src.eval.validate_predictions import load_validated_predictions


def load_scores(paths: Sequence[Path]) -> dict[str, dict[tuple[str, str], float]]:
    df = load_validated_predictions(paths)
    out: dict[str, dict[tuple[str, str], float]] = {}
    for model in df["model_name"].unique().to_list():
        sub = df.filter(pl.col("model_name") == model)
        out[str(model)] = {(str(d), str(g)): float(s) for d, g, s in sub.select(["disease_id", "drug_id", "score"]).iter_rows()}
    return out


def pair_wins(scores: dict[tuple[str, str], float], pairs: list[tuple[str, str, str]]) -> np.ndarray:
    w = np.empty(len(pairs))
    for i, (d, b, h) in enumerate(pairs):
        sb, sh = scores[(d, b)], scores[(d, h)]
        w[i] = 1.0 if sb > sh else (0.5 if sb == sh else 0.0)
    return w


def disease_means(w: np.ndarray, dis_idx: np.ndarray, n_dis: int) -> np.ndarray:
    return np.bincount(dis_idx, weights=w, minlength=n_dis) / np.bincount(dis_idx, minlength=n_dis)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_config_arg(ap)
    add_data_dir_arg(ap)
    ap.add_argument("--predictions", nargs="+", type=Path, required=True)
    ap.add_argument("--matched-pairs", type=Path, default=None)
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    a = ap.parse_args(argv)

    app_cfg = load_config(a.config) if a.config else get_config()
    ec = app_cfg.eval
    pc = app_cfg.paths
    reference = a.reference or ec.common_support_reference
    n_boot = a.n_boot if a.n_boot is not None else ec.common_support_n_boot
    seed = a.seed if a.seed is not None else ec.seed
    out_csv = a.out_csv or (pc.results_dir / "common_support.csv")
    out_json = a.out_json or (pc.results_dir / "common_support_summary.json")

    scores = load_scores(a.predictions)
    test_pool = split_pool(load_splits(a.splits, data_dir=a.data_dir, config=app_cfg), ec.split)
    mp = load_matched_pairs(a.matched_pairs, data_dir=a.data_dir, config=app_cfg).filter(pl.col("tier") == 1)
    pairs_all = [
        (str(d), str(b), str(h))
        for d, b, h in mp.select(["disease_id", "benefit_drug_id", "harm_drug_id"]).iter_rows()
        if str(b) in test_pool and str(h) in test_pool
    ]
    common = [
        (d, b, h)
        for d, b, h in pairs_all
        if all((d, b) in s and (d, h) in s for s in scores.values())
    ]
    diseases = sorted({d for d, _, _ in common})
    didx = {d: i for i, d in enumerate(diseases)}
    dis_idx = np.array([didx[d] for d, _, _ in common])
    n_dis = len(diseases)
    rng = np.random.default_rng(seed)
    boots = rng.integers(0, n_dis, size=(n_boot, n_dis))

    per_dis = {m: disease_means(pair_wins(s, common), dis_idx, n_dis) for m, s in scores.items()}
    pair_level = {m: float(pair_wins(s, common).mean()) for m, s in scores.items()}
    ref = per_dis.get(reference)
    rows = []
    for m, x in sorted(per_dis.items(), key=lambda kv: -kv[1].mean()):
        bm = x[boots].mean(axis=1)
        row = {"model": m, "n_pairs": len(common), "n_diseases": n_dis,
               "acc_disease_macro": float(x.mean()), "ci_lo": float(np.quantile(bm, 0.025)), "ci_hi": float(np.quantile(bm, 0.975)),
               "acc_pair_level": pair_level[m]}
        if ref is not None and m != reference:
            diff = (x[boots] - ref[boots]).mean(axis=1)
            row.update(diff_vs_ref=float(x.mean() - ref.mean()), diff_lo=float(np.quantile(diff, 0.025)), diff_hi=float(np.quantile(diff, 0.975)))
        rows.append(row)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out_csv)
    out_json.write_text(json.dumps({"n_pairs_common": len(common), "n_pairs_tier1_in_pool": len(pairs_all),
                                    "n_diseases_common": n_dis, "reference": reference, "models": sorted(scores)}, indent=2) + "\n")
    print(f"common support: {len(common)} of {len(pairs_all)} pairs, {n_dis} diseases (reference {reference})")
    for r in rows:
        d = f"  diff vs ref {r['diff_vs_ref']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]" if "diff_vs_ref" in r else ""
        print(f"{r['model']:28s} {r['acc_disease_macro']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]{d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
