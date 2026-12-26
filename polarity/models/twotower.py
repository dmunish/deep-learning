"""Inductive two-tower neural baseline for cold-drug and double-cold splits (M2.5).

The drug tower reads only *features* (1024-bit Morgan fingerprint + signed target-action vector); the
disease tower reads a gene multi-hot projection (``gene_indices`` / ``gene_vals``). Neither uses a
transductive per-entity embedding, so an unseen drug or disease still gets a representation.

Two heads share the towers: ``IND vs unknown`` and ``CONTRA vs unknown`` (3-way multi-task
sampling: indication positives, contraindication positives, unknown negatives). Unknown pairs are
never treated as verified harm, so ``Hits@10`` on unlabelled drugs stays meaningful.

Also here: ``gbdt_baseline``, a gradient-boosted *non-DL* tabular sanity check on pair-structure
features (target/gene overlap), clearly labelled as such in every table.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from polarity.core import arms, paths
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from polarity.data.features import unpack_fp_b64
from polarity.eval import harness as H
from polarity.core.schemas import FP_BITS

DEFAULT_CONTRA_TIERS = arms.train_contra_tiers()  # config/training.yaml, decision Q1


@dataclass(frozen=True)
class TwoTowerConfig:
    hidden: int = 256
    out_dim: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 40
    batch: int = 1024
    neg_per_pos: int = 4
    contra_as_ind_negative: float = 0.0  # weight of CONTRA pairs as extra IND negatives (0 = unknown-only)
    dropout: float = 0.1
    seed: int = 42
    patience: int = 6
    eval_every: int = 1
    device: str = "cpu"
    head: str = "ind"  # ind | diff
    max_steps_per_epoch: int | None = None


class Features:
    """Dense/sparse feature tensors for every drug and disease in a benchmark directory."""

    def __init__(self, bench_dir: Path | str, device: str = "cpu") -> None:
        bench = Path(bench_dir)
        drugs = pl.read_parquet(bench / "drug_features.parquet").sort("drug_id")
        dis = pl.read_parquet(bench / "disease_features.parquet").sort("disease_id")
        self.vocab = len(json.loads((bench / "target_vocab.json").read_text(encoding="utf-8")))
        self.drug_ids, self.disease_ids = drugs["drug_id"].to_list(), dis["disease_id"].to_list()
        self.drug_index = {d: i for i, d in enumerate(self.drug_ids)}
        self.disease_index = {d: i for i, d in enumerate(self.disease_ids)}
        fp = np.zeros((len(drugs), FP_BITS), dtype=np.float32)
        for i, (b, has) in enumerate(drugs.select("morgan_fp_1024_b64", "has_structure").iter_rows()):
            if has:
                fp[i] = unpack_fp_b64(b)
        self.fp = torch.from_numpy(fp).to(device)
        self.drug_bag = self._bag(drugs["target_action_indices"].to_list(), drugs["target_action_vals"].to_list(), device)
        self.dis_bag = self._bag(dis["gene_indices"].to_list(), dis["gene_vals"].to_list(), device)
        self.has_features = torch.tensor(
            [bool(h) or len(t) > 0 for h, t in zip(drugs["has_structure"].to_list(), drugs["target_action_indices"].to_list())]
        )

    @staticmethod
    def _bag(idx: list[list[int]], vals: list[list[float]], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_i = torch.tensor([i for row in idx for i in row], dtype=torch.long)
        flat_v = torch.tensor([v for row in vals for v in row], dtype=torch.float32)
        offsets = torch.tensor(np.cumsum([0] + [len(r) for r in idx[:-1]]), dtype=torch.long)
        lengths = torch.tensor([len(r) for r in idx], dtype=torch.long)
        return flat_i.to(device), flat_v.to(device), torch.stack([offsets, lengths]).to(device)

    def gather_bag(self, bag: tuple[torch.Tensor, torch.Tensor, torch.Tensor], rows: torch.Tensor):
        """Sub-bag for ``rows``: returns ``(indices, weights, offsets)`` for ``EmbeddingBag``."""
        flat_i, flat_v, meta = bag
        offs, lens = meta[0][rows], meta[1][rows]
        pieces_i, pieces_v = [], []
        for o, n in zip(offs.tolist(), lens.tolist()):
            pieces_i.append(flat_i[o : o + n])
            pieces_v.append(flat_v[o : o + n])
        indices = torch.cat(pieces_i) if pieces_i else flat_i[:0]
        weights = torch.cat(pieces_v) if pieces_v else flat_v[:0]
        new_off = torch.cumsum(torch.cat([lens.new_zeros(1), lens[:-1]]), 0) if len(lens) else lens
        return indices, weights, new_off


class TwoTower(nn.Module):
    def __init__(self, vocab: int, cfg: TwoTowerConfig) -> None:
        super().__init__()
        h, d = cfg.hidden, cfg.out_dim
        self.fp = nn.Linear(FP_BITS, h)
        self.t_signed = nn.EmbeddingBag(vocab, h, mode="sum")
        self.t_presence = nn.EmbeddingBag(vocab, h, mode="sum")
        self.drug_mlp = nn.Sequential(nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        self.g_bag = nn.EmbeddingBag(vocab, h, mode="sum")
        self.dis_mlp = nn.Sequential(nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        self.head_ind = nn.Linear(d, d, bias=False)
        self.head_con = nn.Linear(d, d, bias=False)
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.bias_ind = nn.Parameter(torch.tensor(-2.0))
        self.bias_con = nn.Parameter(torch.tensor(-2.0))

    def drug_repr(self, fp: torch.Tensor, bag: tuple) -> torch.Tensor:
        idx, w, off = bag
        z = self.fp(fp) + self.t_signed(idx, off, per_sample_weights=w) + self.t_presence(idx, off)
        return F.normalize(self.drug_mlp(z), dim=-1)

    def disease_repr(self, bag: tuple) -> torch.Tensor:
        idx, w, off = bag
        return F.normalize(self.dis_mlp(self.g_bag(idx, off, per_sample_weights=w)), dim=-1)

    def logits(self, u: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        li = self.scale * (F.normalize(self.head_ind(u), dim=-1) * d).sum(-1) + self.bias_ind
        lc = self.scale * (F.normalize(self.head_con(u), dim=-1) * d).sum(-1) + self.bias_con
        return li, lc


class TwoTowerTrainer:
    def __init__(self, bench_dir: Path | str, split_name: str, cfg: TwoTowerConfig, ckpt_dir: Path | str | None = None,
                 contra_tiers: tuple[str, ...] = DEFAULT_CONTRA_TIERS) -> None:
        self.cfg, self.split = cfg, split_name
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        bench = Path(bench_dir)
        self.feat = Features(bench, cfg.device)
        self.labels = pl.read_parquet(bench / "labels_safety.parquet")
        self.matched = pl.read_parquet(bench / "matched_pairs.parquet")
        col = f"split_{split_name}"
        train = self.labels.filter(pl.col(col) == "train")

        def pairs(tiers: list[str]) -> np.ndarray:
            sub = train.filter(pl.col("tier").is_in(tiers))
            return np.array([(self.feat.drug_index[d], self.feat.disease_index[s])
                             for d, s in sub.select("drug_id", "disease_id").iter_rows()], dtype=np.int64).reshape(-1, 2)

        self.ind, self.con = pairs(["indication"]), pairs(list(contra_tiers))
        self.labeled = {(int(a), int(b)) for a, b in np.concatenate([pairs(["indication", *contra_tiers])])}
        self.train_drugs = np.unique(np.concatenate([self.ind[:, 0], self.con[:, 0]])) if len(self.ind) else np.array([], dtype=np.int64)
        self.train_dis = np.unique(np.concatenate([self.ind[:, 1], self.con[:, 1]])) if len(self.ind) else np.array([], dtype=np.int64)
        torch.manual_seed(cfg.seed)
        self.model = TwoTower(self.feat.vocab, cfg).to(cfg.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.ev = {p: H.make_eval_set(self.labels, self.matched, split_name, p) for p in ("val", "cal", "test")}
        from polarity.eval.shortcut import covariates_from_bench

        self.cov = covariates_from_bench(bench, split_name, contra_tiers)
        self.history: list[dict[str, Any]] = []
        self.best = {"score": -math.inf, "epoch": 0}
        self.bad = 0
        self.epoch = 0

    # ------------------------------------------------------------------ batches
    def _unknown(self, n: int) -> np.ndarray:
        out = []
        while len(out) < n:
            d = self.train_drugs[torch.randint(0, len(self.train_drugs), (n,), generator=self.gen).numpy()]
            s = self.train_dis[torch.randint(0, len(self.train_dis), (n,), generator=self.gen).numpy()]
            out.extend((int(a), int(b)) for a, b in zip(d, s) if (int(a), int(b)) not in self.labeled)
        return np.array(out[:n], dtype=np.int64)

    def _logits(self, pairs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        dr = torch.as_tensor(pairs[:, 0], device=self.cfg.device)
        di = torch.as_tensor(pairs[:, 1], device=self.cfg.device)
        u = self.model.drug_repr(self.feat.fp[dr], self.feat.gather_bag(self.feat.drug_bag, dr))
        d = self.model.disease_repr(self.feat.gather_bag(self.feat.dis_bag, di))
        return self.model.logits(u, d)

    def train_epoch(self) -> dict[str, float]:
        c = self.cfg
        self.model.train()
        n = max(len(self.ind), len(self.con))
        steps = max(1, math.ceil(n / c.batch))
        if c.max_steps_per_epoch:
            steps = min(steps, c.max_steps_per_epoch)
        pi = torch.randperm(len(self.ind), generator=self.gen).numpy()
        pc = torch.randperm(len(self.con), generator=self.gen).numpy() if len(self.con) else np.array([], dtype=int)
        tot = {"loss": 0.0, "L_IND": 0.0, "L_CONTRA": 0.0}
        bi, bc = math.ceil(len(self.ind) / steps), math.ceil(len(self.con) / steps)
        for s in range(steps):
            ind = self.ind[pi[s * bi : (s + 1) * bi]]
            con = self.con[pc[s * bc : (s + 1) * bc]] if len(self.con) else np.zeros((0, 2), dtype=np.int64)
            unk = self._unknown(c.neg_per_pos * max(1, len(ind) + len(con)))
            batch = np.concatenate([ind, con, unk])
            li, lc = self._logits(batch)
            ni, nc = len(ind), len(con)
            y_ind = torch.zeros(len(batch), device=c.device)
            y_ind[:ni] = 1.0
            w_ind = torch.ones(len(batch), device=c.device)
            w_ind[ni : ni + nc] = c.contra_as_ind_negative  # CONTRA rows: weight 0 unless opted in
            l_ind = (F.binary_cross_entropy_with_logits(li, y_ind, reduction="none") * w_ind).sum() / w_ind.sum()
            keep = torch.ones(len(batch), dtype=torch.bool, device=c.device)
            keep[:ni] = False  # IND positives are not evidence about CONTRA ("unknown" only)
            y_con = torch.zeros(len(batch), device=c.device)
            y_con[ni : ni + nc] = 1.0
            l_con = F.binary_cross_entropy_with_logits(lc[keep], y_con[keep]) if nc else torch.zeros((), device=c.device)
            loss = l_ind + l_con
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            tot["loss"] += float(loss.detach())
            tot["L_IND"] += float(l_ind.detach())
            tot["L_CONTRA"] += float(l_con.detach())
        return {k: v / steps for k, v in tot.items()}

    # ------------------------------------------------------------------ scoring / eval
    @torch.no_grad()
    def score(self, ev: H.EvalSet, head: str | None = None) -> dict[str, dict[str, float]]:
        head = head or self.cfg.head
        self.model.eval()
        drugs = [d for d in sorted(ev.pool) if d in self.feat.drug_index and bool(self.feat.has_features[self.feat.drug_index[d]])]
        if not drugs:
            return {}
        dr = torch.tensor([self.feat.drug_index[d] for d in drugs], device=self.cfg.device)
        u = self.model.drug_repr(self.feat.fp[dr], self.feat.gather_bag(self.feat.drug_bag, dr))
        out = {}
        for dis in ev.diseases:
            if dis not in self.feat.disease_index:
                continue
            di = torch.tensor([self.feat.disease_index[dis]], device=self.cfg.device)
            d = self.model.disease_repr(self.feat.gather_bag(self.feat.dis_bag, di)).expand(len(drugs), -1)
            li, lc = self.model.logits(u, d)
            s = li if head == "ind" else li - lc
            out[dis] = dict(zip(drugs, s.cpu().tolist()))
        return out

    def evaluate_val(self) -> dict[str, float] | None:
        ev = self.ev["val"]
        if not ev.diseases:
            return None
        m = H.macro(H.per_disease_metrics(self.score(ev), ev, seed=self.cfg.seed))
        return {k: m.get(k, float("nan")) for k in ("hits_at_10", "polarity_auroc", "matched_pair_acc")}

    def _save(self) -> None:
        if not self.ckpt_dir:
            return
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        state = {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "gen": self.gen.get_state(),
                 "torch": torch.get_rng_state(), "python": random.getstate(), "epoch": self.epoch,
                 "history": self.history, "best": self.best, "bad": self.bad, "cfg": asdict(self.cfg)}
        torch.save(state, self.ckpt_dir / "last.pt.tmp")
        (self.ckpt_dir / "last.pt.tmp").replace(self.ckpt_dir / "last.pt")

    def load(self) -> bool:
        if not self.ckpt_dir or not (self.ckpt_dir / "last.pt").exists():
            return False
        s = torch.load(self.ckpt_dir / "last.pt", weights_only=False)
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
        self.gen.set_state(s["gen"])
        torch.set_rng_state(s["torch"].cpu())
        random.setstate(s["python"])
        self.epoch, self.history, self.best, self.bad = s["epoch"], s["history"], s["best"], s["bad"]
        return True

    def fit(self, *, resume: bool = False, on_epoch=None) -> dict[str, Any]:
        if resume:
            self.load()
        t0 = time.time()
        while self.epoch < self.cfg.epochs:
            row = self.train_epoch()
            self.epoch += 1
            row["epoch"] = self.epoch
            if self.epoch % self.cfg.eval_every == 0:
                m = self.evaluate_val()
                if m:
                    row.update({f"val_{k}": v for k, v in m.items()})
                    score = m["hits_at_10"] + m["polarity_auroc"]
                    if score > self.best["score"] + 1e-4:
                        self.best, self.bad = {"score": score, "epoch": self.epoch}, 0
                        if self.ckpt_dir:
                            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
                            torch.save(self.model.state_dict(), self.ckpt_dir / "best.pt")
                    else:
                        self.bad += 1
            self.history.append(row)
            self._save()
            if on_epoch:
                on_epoch(row)
            if self.bad >= self.cfg.patience:
                break
        if self.ckpt_dir and (self.ckpt_dir / "best.pt").exists():
            self.model.load_state_dict(torch.load(self.ckpt_dir / "best.pt"))
        scores = {p: self.score(self.ev[p]) for p in ("val", "cal", "test")}
        thr = H.fit_thresholds(scores["cal"], self.ev["cal"]) if self.ev["cal"].diseases else {}
        metrics = {p: {k: v for k, v in H.evaluate(scores[p], self.ev[p], thresholds=thr, covariates=self.cov).items() if k != "per_disease"}
                   for p in scores}
        return {"config": asdict(self.cfg), "history": self.history, "best": self.best, "metrics": metrics,
                "scores": scores, "seconds": time.time() - t0, "epochs_run": self.epoch}


# ----------------------------------------------------------------------------- non-DL tabular check


class GbdtModel:
    """Fitted tabular model with a ``predict(pairs)`` over arbitrary (drug, disease) pairs."""

    def __init__(self, feat, clf) -> None:
        self.feat, self.clf = feat, clf

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        X = np.array([self.feat(d, s) for d, s in pairs], dtype=np.float32)
        return self.clf.predict_proba(X)[:, 1].tolist()


def fit_gbdt(bench_dir: Path | str, split_name: str, seed: int = 42, *, contra_as_negative: bool = False,
             include_ncon: bool = False) -> GbdtModel:
    """Train the tabular check on the train partition of ``split_name``.

    Features per (drug, disease): #targets, #disease genes, #shared genes, #shared inhibited / activated genes and,
    **only if** ``include_ncon``, the drug's training contraindication count. That count is a drug-level label-derived
    shortcut (and with ``contra_as_negative`` every explicit negative has count >= 1 by construction), so it is off by
    default and reported as a separate, explicitly leaky variant.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    bench = Path(bench_dir)
    drugs = pl.read_parquet(bench / "drug_features.parquet")
    dis = pl.read_parquet(bench / "disease_features.parquet")
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    train = labels.filter(pl.col(f"split_{split_name}") == "train")
    tgt = {d: dict(zip(i, v)) for d, i, v in drugs.select("drug_id", "target_action_indices", "target_action_vals").iter_rows()}
    genes = {d: set(i) for d, i in dis.select("disease_id", "gene_indices").iter_rows()}
    ncon = dict(train.filter(pl.col("tier").is_in(DEFAULT_CONTRA_TIERS)).group_by("drug_id").len().iter_rows())

    def feat(drug: str, disease: str) -> list[float]:
        t, g = tgt.get(drug, {}), genes.get(disease, set())
        shared = [k for k in t if k in g]
        row = [len(t), len(g), len(shared), sum(1 for k in shared if t[k] < 0), sum(1 for k in shared if t[k] > 0)]
        return row + [float(ncon.get(drug, 0))] if include_ncon else row

    rng = np.random.default_rng(seed)
    pos = list(train.filter(pl.col("tier") == "indication").select("drug_id", "disease_id").iter_rows())
    tdrugs = sorted({d for d, _ in pos})
    tdis = sorted({s for _, s in pos})
    labeled = set(train.select("drug_id", "disease_id").iter_rows())
    neg = []
    while len(neg) < 4 * len(pos) and tdrugs:
        d, s = tdrugs[rng.integers(len(tdrugs))], tdis[rng.integers(len(tdis))]
        if (d, s) not in labeled:
            neg.append((d, s))
    explicit = (list(train.filter(pl.col("tier").is_in(DEFAULT_CONTRA_TIERS)).select("drug_id", "disease_id").iter_rows())
                if contra_as_negative else [])
    X = np.array([feat(d, s) for d, s in pos + neg + explicit], dtype=np.float32)
    y = np.array([1] * len(pos) + [0] * (len(neg) + len(explicit)))
    return GbdtModel(feat, HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(X, y))


def gbdt_baseline(bench_dir: Path | str, split_name: str, seed: int = 42, *, contra_as_negative: bool = False,
                   include_ncon: bool = False, parts: tuple[str, ...] = ("val", "cal", "test"),
                   max_diseases: int | None = None, max_pool: int | None = None) -> dict[str, Any]:
    """Gradient-boosted trees on pair-structure features. **Non-DL** sanity check, never a headline row.

    Trained on ``indication`` vs sampled ``unknown`` train pairs; with ``contra_as_negative`` the known train
    contraindications are added as explicit negatives (the tabular analogue of harm-aware training). Without them a
    model never sees an opposing sign, which is the polarity-blindness mechanism the benchmark audits.
    """
    bench = Path(bench_dir)
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    model = fit_gbdt(bench, split_name, seed, contra_as_negative=contra_as_negative, include_ncon=include_ncon)
    rng = np.random.default_rng(seed)

    from polarity.eval.shortcut import covariates_from_bench

    cov = covariates_from_bench(bench, split_name)
    out: dict[str, Any] = {"model": "gbdt_non_dl_sanity_check", "split": split_name, "seed": seed,
                           "contra_as_negative": contra_as_negative, "include_ncon": include_ncon,
                           "subsample": {"max_diseases": max_diseases, "max_pool": max_pool}}
    for part in parts:
        ev = H.make_eval_set(labels, matched, split_name, part)
        pool = sorted(ev.pool)
        if max_diseases is not None and len(ev.diseases) > max_diseases:
            ev.diseases = sorted(rng.choice(ev.diseases, size=max_diseases, replace=False).tolist())
        if max_pool is not None and len(pool) > max_pool:
            must = {d for s in ev.diseases for d in (*ev.benefit[s], *ev.harm[s])} & set(pool)
            rest = sorted(set(pool) - must)
            keep = rng.choice(rest, size=max(0, max_pool - len(must)), replace=False).tolist() if rest else []
            pool = sorted(must | set(keep))
            ev.pool = set(pool)
        scores = {s: dict(zip(pool, model.predict([(d, s) for d in pool]))) for s in ev.diseases}
        out[part] = {k: v for k, v in H.evaluate(scores, ev, covariates=cov).items() if k != "per_disease"}
    return out


VARIANTS = ("ind_only", "joint_contra", "decoupled")  # the three loss variants the experiments compare


def build_parser():
    import argparse

    from polarity.models import checkpoints

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "gbdt"])
    ap.add_argument("--bench", default=str(paths.release_dir()))
    ap.add_argument("--split", default="cold_drug_tanimoto")
    ap.add_argument("--variant", choices=list(VARIANTS), default="decoupled",
                    help="ind_only: IND vs unknown; joint_contra: contraindications also IND negatives; "
                         "decoupled: separate IND and CONTRA heads, score = IND - CONTRA")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(paths.results_dir() / "twotower"))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-temporal", action="store_true", help="skip the Open Targets temporal-test scoring (default: config/training.yaml)")
    ap.add_argument("--keep-checkpoints", choices=checkpoints.KEEP, default=None,
                    help="what to keep of the weights after a run (default: config/training.yaml)")
    return ap


def main(argv=None) -> int:
    """CLI. ``train`` is the GPU task (also runs on CPU for tiny benchmarks); ``gbdt`` is CPU.

        python -m polarity.models.twotower train --bench data/releases/pilot --split cold_drug_tanimoto \
            --variant decoupled --device cuda --seeds 42 43 44 --out results/pilot/twotower
    """
    import argparse

    from polarity.core import provenance
    from polarity.eval.predictions import write_predictions_jsonl
    from polarity.experiments import prospective
    from polarity.models import checkpoints

    ap = build_parser()
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    temporal_enabled = False if a.no_temporal else prospective.temporal_enabled()
    keep = a.keep_checkpoints or checkpoints.default_keep()
    provenance.stamp(out, a.bench, command=f"polarity.models.twotower {a.cmd}", split=a.split, variant=a.variant,
                     seeds=a.seeds, epochs=a.epochs, temporal=temporal_enabled, keep_checkpoints=keep)
    if a.cmd == "gbdt":
        for flag in (False, True):
            res = gbdt_baseline(a.bench, a.split, contra_as_negative=flag, include_ncon=False)
            name = f"gbdt_{'contra_neg' if flag else 'ind_only'}_{a.split}"
            (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
            print(name, {k: res["test"].get(k) for k in ("hits_at_10", "polarity_auroc", "sc_matched_degree", "sc_within_drug")})
        return 0
    variants = {"ind_only": dict(contra_as_ind_negative=0.0, head="ind"),
                "joint_contra": dict(contra_as_ind_negative=1.0, head="ind"),
                "decoupled": dict(contra_as_ind_negative=0.0, head="diff")}[a.variant]
    temporal = prospective.load_temporal(a.bench, a.split, enabled=temporal_enabled)
    for seed in a.seeds:
        cfg = TwoTowerConfig(epochs=a.epochs, seed=seed, device=a.device, max_steps_per_epoch=a.max_steps, **variants)
        cell = out / f"{a.variant}_{a.split}_s{seed}"
        if (cell / "result.json").exists():
            print("[skip]", cell.name)
            continue
        tr = TwoTowerTrainer(a.bench, a.split, cfg, cell / "ckpt")
        res = tr.fit(resume=True, on_epoch=lambda r: print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}))
        for part in ("cal", "test"):
            write_predictions_jsonl(
                ({"disease_id": d, "drug_id": u, "score": s, "model_name": cell.name, "split_id": f"{a.split}_{part}"}
                 for d, row in res["scores"][part].items() for u, s in row.items()), cell / f"preds_{part}.jsonl.gz")
        if temporal is not None:
            prospective.write_temporal(cell, cell.name, temporal, tr.score(prospective.query_eval_set(temporal.queries)))
        slim = {k: v for k, v in res.items() if k != "scores"}
        slim["split"] = a.split
        (cell / "result.json").write_text(json.dumps(slim, indent=1, default=float), encoding="utf-8")
        checkpoints.apply_policy(cell / "ckpt", keep)
        print(cell.name, {k: res["metrics"]["test"].get(k) for k in ("hits_at_10", "polarity_auroc", "sc_matched_degree", "sc_within_drug")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
