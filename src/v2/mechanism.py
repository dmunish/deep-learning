"""Synthetic mechanism experiment: why indication-vs-unknown training is polarity blind.

World model (all knobs explicit):
  * each drug has an activity a_d; each (drug, disease) pair has plausibility
    p = z_d . w_j / sqrt(k) + gamma * a_d  (high-activity drugs are "studied everywhere").
  * a pair is *related* with probability sigmoid(p - offset). Related pairs are either
    indications or contraindications; P(harm) = sigmoid(rho * a_d + beta * u_d . v_j / sqrt(k)).
    ``rho`` is the degree/harm confound; ``beta`` is the learnable polarity signal.

Arms (same embedding model f = <e_d, h_j> + b_d, trained on a held-in pair split):
  ind_vs_unknown  indications positive, uniform unlabeled pairs negative (standard KGE/PU setup)
  joint_contra    same, but contraindications added to the negatives
  decoupled       separate IND and CONTRA heads, each vs unlabeled; score = s_ind - s_contra
  degree_prior    drug training degree (no learning)

Metrics on held-out pairs:
  polarity_auroc  indication vs contraindication (0.5 = blind, <0.5 = prefers harm)
  ind_auroc       indication vs unlabeled (the usual link-prediction number)

This shows the mechanism is *sufficient* to produce the effect; it does not prove it is what
happens in OptimusKG. Real-data evidence comes from the Benchmark v2 runs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from src.v2.eval.harness import auroc

ARMS = ("ind_vs_unknown", "joint_contra", "decoupled", "degree_prior")


@dataclass(frozen=True)
class World:
    n_drugs: int = 300
    n_dis: int = 40
    k: int = 8
    gamma: float = 1.0
    offset: float = 2.2
    beta: float = 1.5
    rho: float = 0.0


def make_world(w: World, seed: int):
    rng = np.random.default_rng(seed)
    z, u = rng.normal(size=(2, w.n_drugs, w.k))
    wv, v = rng.normal(size=(2, w.n_dis, w.k))
    a = rng.normal(size=w.n_drugs)
    plaus = z @ wv.T / np.sqrt(w.k) + w.gamma * a[:, None]
    related = rng.random(plaus.shape) < 1 / (1 + np.exp(-(plaus - w.offset)))
    harm_logit = w.rho * a[:, None] + w.beta * (u @ v.T) / np.sqrt(w.k)
    harm = rng.random(plaus.shape) < 1 / (1 + np.exp(-harm_logit))
    ind = related & ~harm
    con = related & harm
    return ind, con


def _split(mask: np.ndarray, rng, frac=0.7):
    idx = np.argwhere(mask)
    rng.shuffle(idx)
    cut = int(len(idx) * frac)
    return idx[:cut], idx[cut:]


class _Head(torch.nn.Module):
    def __init__(self, nd, nj, dim):
        super().__init__()
        self.e = torch.nn.Embedding(nd, dim)
        self.h = torch.nn.Embedding(nj, dim)
        self.b = torch.nn.Embedding(nd, 1)
        for m in (self.e, self.h):
            torch.nn.init.normal_(m.weight, std=0.1)
        torch.nn.init.zeros_(self.b.weight)

    def forward(self, d, j):
        return (self.e(d) * self.h(j)).sum(-1) + self.b(d).squeeze(-1)


def _bce(logits, target, weight=None):
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, weight=weight)


def _train(arm, ind_tr, con_tr, nd, nj, seed, epochs=100, dim=4, wd=1e-2, n_neg=4):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    ind = torch.as_tensor(ind_tr)
    con = torch.as_tensor(con_tr)
    heads = [_Head(nd, nj, dim)] + ([_Head(nd, nj, dim)] if arm == "decoupled" else [])
    opt = torch.optim.Adam([p for h in heads for p in h.parameters()], lr=0.02, weight_decay=wd)

    def unk(n):
        return torch.randint(0, nd, (n,), generator=gen), torch.randint(0, nj, (n,), generator=gen)

    for _ in range(epochs):
        opt.zero_grad()
        nu = len(ind) * n_neg
        ud, uj = unk(nu)
        loss = _bce(heads[0](ind[:, 0], ind[:, 1]), torch.ones(len(ind))) + _bce(heads[0](ud, uj), torch.zeros(nu))
        if arm == "joint_contra":
            loss = loss + _bce(heads[0](con[:, 0], con[:, 1]), torch.zeros(len(con)))
        elif arm == "decoupled":
            ud2, uj2 = unk(len(con) * n_neg)
            loss = loss + _bce(heads[1](con[:, 0], con[:, 1]), torch.ones(len(con))) + _bce(
                heads[1](ud2, uj2), torch.zeros(len(ud2))
            )
        loss.backward()
        opt.step()

    def score(d, j):
        d, j = torch.as_tensor(d), torch.as_tensor(j)
        with torch.no_grad():
            s = heads[0](d, j)
            if arm == "decoupled":
                s = s - heads[1](d, j)
            return s.numpy()

    return score


def run_one(w: World, arm: str, seed: int) -> dict:
    ind, con = make_world(w, seed)
    rng = np.random.default_rng(seed + 1000)
    ind_tr, ind_te = _split(ind, rng)
    con_tr, con_te = _split(con, rng)
    if arm == "degree_prior":
        deg = np.bincount(np.r_[ind_tr[:, 0], con_tr[:, 0]], minlength=w.n_drugs).astype(float)
        score = lambda d, j: deg[np.asarray(d)]  # noqa: E731
    else:
        score = _train(arm, ind_tr, con_tr, w.n_drugs, w.n_dis, seed)
    unl = np.argwhere(~(ind | con))
    unl = unl[rng.choice(len(unl), size=min(len(unl), 5 * len(ind_te)), replace=False)]
    s_ind = score(ind_te[:, 0], ind_te[:, 1])
    s_con = score(con_te[:, 0], con_te[:, 1])
    s_unl = score(unl[:, 0], unl[:, 1])
    return {
        "arm": arm, "seed": seed, "rho": w.rho,
        "polarity_auroc": float(auroc(s_ind, s_con)),
        "ind_auroc": float(auroc(s_ind, s_unl)),
        "n_ind_test": int(len(s_ind)), "n_con_test": int(len(s_con)),
    }


def sweep(rhos=(0.0, 0.5, 1.0, 1.5, 2.0), seeds=range(5), arms=ARMS, world: World | None = None, epochs_scale=None):
    world = world or World()
    rows = []
    for rho in rhos:
        w = World(**{**asdict(world), "rho": rho})
        for arm in arms:
            for s in seeds:
                rows.append(run_one(w, arm, s))
    return rows


def summarize(rows):
    out = {}
    for r in rows:
        out.setdefault((r["rho"], r["arm"]), []).append(r)
    table = []
    for (rho, arm), rs in sorted(out.items()):
        pa = np.array([x["polarity_auroc"] for x in rs])
        ia = np.array([x["ind_auroc"] for x in rs])
        table.append({"rho": rho, "arm": arm, "polarity_auroc": float(pa.mean()), "polarity_sd": float(pa.std()),
                      "ind_auroc": float(ia.mean()), "n_seeds": len(rs)})
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results/mechanism/synthetic_sweep.json"))
    a = ap.parse_args(argv)
    rows = sweep(seeds=range(a.seeds))
    table = summarize(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"table": table, "rows": rows}, indent=1))
    print(f"{'rho':>4} {'arm':<16} {'polarity':>9} {'sd':>6} {'ind_auroc':>9}")
    for t in table:
        print(f"{t['rho']:>4} {t['arm']:<16} {t['polarity_auroc']:>9.3f} {t['polarity_sd']:>6.3f} {t['ind_auroc']:>9.3f}")


if __name__ == "__main__":
    main()
