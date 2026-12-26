"""KGE trainer for Phase 2 (M2.1, M2.4).

Features required by the plan: full per-epoch checkpoints (weights, optimizer, scheduler, every RNG
state) so a Colab disconnect loses at most one epoch; per-relation loss and gradient-norm logging
(``L_BG``, ``L_IND``, ``L_CONTRA``); early stopping and model selection on *validation ranking
metrics* (Hits@10 + polarity AUROC, Pareto front kept), never on aggregate validation loss.

``stream_mode="joint"`` reproduces Phase 1 (one mixed batch, one mean loss).
``stream_mode="decoupled"`` is the proposed loss ``L = L_BG + lambda_IND*L_IND +
lambda_CONTRA*L_CONTRA`` with separate normalisation per stream and the (curriculum) hard-negative
schedule applied only inside ``L_IND``.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from polarity.eval import harness as H
from polarity.models.kge import models
from polarity.models.kge.data import GraphData
from polarity.models.kge.losses import per_triple_loss
from polarity.models.kge.sampling import NegConfig, NegativeSampler


@dataclass(frozen=True)
class TrainConfig:
    model: str = "rotate"
    dim: int = 128
    gamma: float = 9.0
    lr: float = 1e-3
    epochs: int = 30
    batch_bg: int = 4096
    n_neg: int = 16
    loss: str = "nssa"
    adv_temp: float = 1.0
    margin: float = 6.0
    stream_mode: str = "decoupled"  # joint (Phase 1) | decoupled (proposed)
    lambda_ind: float = 1.0
    lambda_contra: float = 1.0
    neg: NegConfig = field(default_factory=NegConfig)
    head: str = "ind"  # ind | diff | dual (inference head used for selection and predictions)
    seed: int = 42
    scheduler: str = "cosine"  # cosine | none
    eval_every: int = 1
    patience: int = 5
    checkpoint_every: int = 1  # epochs between resume-file saves (about 590 MB at size 256); the last epoch and a stop always save
    min_delta: float = 1e-4
    select: str = "sum"  # sum (hits+auroc) | hits | auroc
    device: str = "cpu"
    log_grad_norm: bool = True
    grad_log_every: int = 50
    max_steps_per_epoch: int | None = None  # test/smoke cap

    def __post_init__(self) -> None:
        if self.stream_mode not in {"joint", "decoupled"}:
            raise ValueError("stream_mode must be 'joint' or 'decoupled'")
        if self.head not in {"ind", "diff", "dual"} or self.select not in {"sum", "hits", "auroc"}:
            raise ValueError("bad head/select")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------------- scoring heads


def score_partition(
    model: models.KGEModel,
    graph: GraphData,
    ev: H.EvalSet,
    head: str = "ind",
    *,
    device: str = "cpu",
    diseases: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Score every scorable pool drug for each disease with the chosen inference head.

    ``ind``: ``f(u,IND,d)``; ``diff``: ``f(u,IND,d) - f(u,CONTRA,d)``; ``dual``: difference of the
    per-relation log-softmax over the candidate pool, i.e. ``log p(u|d,IND) - log p(u|d,CONTRA)``.
    Drugs without any training-graph edge are omitted (coverage), never scored as zero.
    """
    drugs = sorted(d for d in ev.pool if d in graph.scorable_drugs)
    if not drugs:
        return {}
    ids = torch.tensor([graph.entity2id[d] for d in drugs], dtype=torch.long, device=device)
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for dis in diseases if diseases is not None else ev.diseases:
        if dis not in graph.entity2id:
            continue
        di = graph.entity2id[dis]
        s_ind = model.score_drugs(ids, graph.rel_ind, di)
        if head == "ind":
            s = s_ind
        else:
            s_con = model.score_drugs(ids, graph.rel_contra, di)
            s = s_ind - s_con if head == "diff" else (
                torch.log_softmax(s_ind, 0) - torch.log_softmax(s_con, 0)
            )
        out[dis] = dict(zip(drugs, s.cpu().tolist()))
    return out


# ----------------------------------------------------------------------------- trainer


def _dominates(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    return a["hits"] >= b["hits"] and a["auroc"] >= b["auroc"] and (a["hits"] > b["hits"] or a["auroc"] > b["auroc"])


class Trainer:
    def __init__(self, graph: GraphData, cfg: TrainConfig, ckpt_dir: Path | str | None = None) -> None:
        self.graph, self.cfg = graph, cfg
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        self.model = models.make_model(cfg.model, graph.n_entities, graph.n_relations, cfg.dim, cfg.gamma).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=max(1, cfg.epochs))
            if cfg.scheduler == "cosine" else None
        )
        t = lambda a: torch.as_tensor(a, dtype=torch.long)  # noqa: E731
        self.bg, self.ind, self.con = t(graph.bg), t(graph.ind), t(graph.contra)
        contra_pairs = self.con[:, [0, 2]] if len(self.con) else torch.zeros((0, 2), dtype=torch.long)
        self.sampler = NegativeSampler(
            drug_ids=t(graph.drug_ids), disease_ids=t(graph.disease_ids),
            all_entities=torch.arange(graph.n_entities), degree=t(graph.degree),
            contra_pairs=contra_pairs, n_ind=len(self.ind), n_neg=cfg.n_neg, cfg=cfg.neg, seed=cfg.seed,
        )
        self.ev = {p: H.make_eval_set(graph.labels, graph.matched, graph.split_name, p) for p in ("val", "cal", "test")}
        from polarity.eval.shortcut import covariates_from_graph

        self.cov = covariates_from_graph(graph)
        self.history: list[dict[str, Any]] = []
        self.pareto: list[dict[str, float]] = []
        self.best = {"score": -math.inf, "epoch": -1}
        self.bad_evals = 0
        self.epoch = 0
        self._step = 0

    # ------------------------------------------------------------------ losses
    def _stream(self, kind: str, pos: torch.Tensor, idx: torch.Tensor, epoch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-triple loss ``(B,)`` and regulariser for one stream."""
        s = self.sampler
        neg = (s.indication(pos, idx, epoch, self.model) if kind == "ind"
               else s.background(pos) if kind == "bg" else s.contra_stream(pos))
        pos, neg = pos.to(self.device), neg.to(self.device)
        sp = self.model.score_triples(pos)
        sn = self.model.score_triples(neg)
        loss = per_triple_loss(self.cfg.loss, sp, sn, adv_temp=self.cfg.adv_temp, margin=self.cfg.margin)
        return loss, self.model.regularizer(pos)

    def _epoch_batches(self, steps: int):
        """Yield per-step ``{kind: (pos, idx)}`` dicts; epoch covers every label triple once."""
        g = self.sampler.gen
        c = self.cfg
        if c.stream_mode == "joint":
            allp = torch.cat([self.bg, self.ind, self.con])
            kinds = torch.cat([torch.zeros(len(self.bg)), torch.ones(len(self.ind)), 2 * torch.ones(len(self.con))]).long()
            offs = torch.cat([torch.zeros(len(self.bg)), torch.arange(len(self.ind)), torch.arange(len(self.con))]).long()
            perm = torch.randperm(len(allp), generator=g)
            size = math.ceil(len(allp) / steps)
            for s in range(steps):
                sel = perm[s * size : (s + 1) * size]
                batch = {}
                for k, name in enumerate(("bg", "ind", "con")):
                    m = sel[kinds[sel] == k]
                    if len(m):
                        batch[name] = (allp[m], offs[m])
                yield batch
        else:
            perm_i = torch.randperm(len(self.ind), generator=g)
            perm_c = torch.randperm(len(self.con), generator=g)
            bi, bc = math.ceil(len(self.ind) / steps), math.ceil(len(self.con) / steps)
            for s in range(steps):
                batch = {}
                if len(self.bg):
                    bi_ = torch.randint(0, len(self.bg), (c.batch_bg,), generator=g)
                    batch["bg"] = (self.bg[bi_], bi_)
                if len(self.ind):
                    sel = perm_i[s * bi : (s + 1) * bi]
                    if len(sel):
                        batch["ind"] = (self.ind[sel], sel)
                if len(self.con):
                    sel = perm_c[s * bc : (s + 1) * bc]
                    if len(sel):
                        batch["con"] = (self.con[sel], sel)
                yield batch

    def steps_per_epoch(self) -> int:
        n = len(self.bg) if self.cfg.stream_mode == "decoupled" and len(self.bg) else (
            len(self.bg) + len(self.ind) + len(self.con))
        steps = max(1, math.ceil(n / self.cfg.batch_bg))
        return min(steps, self.cfg.max_steps_per_epoch) if self.cfg.max_steps_per_epoch else steps

    def train_epoch(self) -> dict[str, float]:
        c, e = self.cfg, self.epoch
        self.model.train()
        steps = self.steps_per_epoch()
        sums = {"L_BG": 0.0, "L_IND": 0.0, "L_CONTRA": 0.0, "loss": 0.0}
        counts = {"L_BG": 0, "L_IND": 0, "L_CONTRA": 0}
        gnorm: dict[str, list[float]] = {"gn_BG": [], "gn_IND": [], "gn_CONTRA": []}
        names = {"bg": "L_BG", "ind": "L_IND", "con": "L_CONTRA"}
        for batch in self._epoch_batches(steps):
            self.opt.zero_grad(set_to_none=True)
            per: dict[str, torch.Tensor] = {}
            reg = torch.zeros((), device=self.device)
            for kind, (pos, idx) in batch.items():
                loss, r = self._stream(kind, pos, idx, e)
                per[kind] = loss
                reg = reg + r
            if c.stream_mode == "joint":
                total = torch.cat(list(per.values())).mean() + reg
                stream_means = {k: v.mean() for k, v in per.items()}
            else:
                stream_means = {k: v.mean() for k, v in per.items()}
                w = {"bg": 1.0, "ind": c.lambda_ind, "con": c.lambda_contra}
                total = sum(w[k] * stream_means[k] for k in stream_means) + reg
            if c.log_grad_norm and c.stream_mode == "decoupled" and self._step % c.grad_log_every == 0:
                for k, m in stream_means.items():
                    (g,) = torch.autograd.grad(m, self.model.entity_weight(), retain_graph=True, allow_unused=True)
                    if g is not None:
                        gnorm["gn_" + names[k][2:]].append(float(g.norm()))
            total.backward()
            self.opt.step()
            self._step += 1
            sums["loss"] += float(total.detach())
            for k, m in stream_means.items():
                sums[names[k]] += float(m.detach())
                counts[names[k]] += 1
        row = {"epoch": e, "steps": steps, "alpha": c.neg.alpha_at(e), "lr": self.opt.param_groups[0]["lr"],
               "loss": sums["loss"] / steps}
        for name in ("L_BG", "L_IND", "L_CONTRA"):
            row[name] = sums[name] / counts[name] if counts[name] else float("nan")
        for name, v in gnorm.items():
            row[name] = float(np.mean(v)) if v else float("nan")
        if self.sched is not None:
            self.sched.step()
        return row

    # ------------------------------------------------------------------ evaluation / selection
    def evaluate_val(self) -> dict[str, float] | None:
        ev = self.ev["val"]
        if not ev.diseases:
            return None
        scores = score_partition(self.model, self.graph, ev, self.cfg.head, device=self.cfg.device)
        macro = H.macro(H.per_disease_metrics(scores, ev, seed=self.cfg.seed))
        return {k: macro.get(k, float("nan")) for k in ("hits_at_10", "mrr", "polarity_auroc", "matched_pair_acc")}

    def _selection_score(self, m: Mapping[str, float]) -> float:
        h, a = m["hits_at_10"], m["polarity_auroc"]
        return {"sum": h + a, "hits": h, "auroc": a}[self.cfg.select]

    def _update_pareto(self, m: Mapping[str, float]) -> None:
        pt = {"epoch": self.epoch, "hits": m["hits_at_10"], "auroc": m["polarity_auroc"]}
        if any(_dominates(p, pt) for p in self.pareto):
            return
        dropped = [p for p in self.pareto if _dominates(pt, p)]
        self.pareto = [p for p in self.pareto if p not in dropped] + [pt]
        if self.ckpt_dir:
            d = self.ckpt_dir / "pareto"
            d.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), d / f"epoch_{self.epoch:04d}.pt")
            for p in dropped:
                (d / f"epoch_{int(p['epoch']):04d}.pt").unlink(missing_ok=True)

    # ------------------------------------------------------------------ checkpointing
    def _state(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(), "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict() if self.sched else None,
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()},
            "sampler": self.sampler.state(), "epoch": self.epoch, "step": self._step,
            "history": self.history, "pareto": self.pareto, "best": self.best, "bad_evals": self.bad_evals,
            "cfg": self.cfg.to_dict(),
        }

    def save_checkpoint(self) -> None:
        if not self.ckpt_dir:
            return
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.ckpt_dir / "last.pt.tmp"
        torch.save(self._state(), tmp)
        target = self.ckpt_dir / "last.pt"
        for attempt in range(10):
            try:
                tmp.replace(target)  # atomic: an interrupted save never corrupts last.pt
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.5)

    def load_checkpoint(self) -> bool:
        if not self.ckpt_dir or not (self.ckpt_dir / "last.pt").exists():
            return False
        s = torch.load(self.ckpt_dir / "last.pt", map_location=self.device, weights_only=False)
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
        if self.sched and s["sched"]:
            self.sched.load_state_dict(s["sched"])
        torch.set_rng_state(s["rng"]["torch"].cpu())
        np.random.set_state(s["rng"]["numpy"])
        random.setstate(s["rng"]["python"])
        self.sampler.load_state(s["sampler"])
        self.epoch, self._step = s["epoch"], s["step"]
        self.history, self.pareto, self.best, self.bad_evals = s["history"], s["pareto"], s["best"], s["bad_evals"]
        return True

    # ------------------------------------------------------------------ main loop
    def fit(self, *, resume: bool = False, on_epoch=None) -> dict[str, Any]:
        if resume:
            self.load_checkpoint()
        t0 = time.time()
        while self.epoch < self.cfg.epochs:
            te = time.time()
            row = self.train_epoch()
            self.epoch += 1  # epochs completed; checkpoints store the next epoch to run
            row["epoch"] = self.epoch
            row["seconds"] = time.time() - te  # training only; the next two columns say where the rest of the epoch went
            tv = time.time()
            if self.epoch % self.cfg.eval_every == 0 or self.epoch == self.cfg.epochs:
                m = self.evaluate_val()
                if m is not None:
                    row.update({f"val_{k}": v for k, v in m.items()})
                    score = self._selection_score(m)
                    self._update_pareto(m)
                    if score > self.best["score"] + self.cfg.min_delta:
                        self.best = {"score": score, "epoch": self.epoch}
                        self.bad_evals = 0
                        if self.ckpt_dir:
                            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
                            torch.save(self.model.state_dict(), self.ckpt_dir / "best.pt")
                    else:
                        self.bad_evals += 1
            row["eval_seconds"] = time.time() - tv
            self.history.append(row)
            stop = self.bad_evals >= self.cfg.patience
            ts = time.time()
            if self.epoch % self.cfg.checkpoint_every == 0 or self.epoch == self.cfg.epochs or stop:
                self.save_checkpoint()
            row["save_seconds"] = time.time() - ts
            if on_epoch:
                on_epoch(row)
            if stop:
                break
        return self.finalize(time.time() - t0)

    def evaluate_heads(self, heads: tuple[str, ...] = ("ind", "diff", "dual")) -> dict[str, dict[str, Any]]:
        """Metrics of the *same trained model* under each inference head (M2.2 scoring-head ablation)."""
        out: dict[str, dict[str, Any]] = {}
        for head in heads:
            sc = {p: score_partition(self.model, self.graph, self.ev[p], head, device=self.cfg.device)
                  for p in ("cal", "test")}
            thr = H.fit_thresholds(sc["cal"], self.ev["cal"]) if self.ev["cal"].diseases else {}
            out[head] = {p: {k: v for k, v in H.evaluate(sc[p], self.ev[p], thresholds=thr, seed=self.cfg.seed, covariates=self.cov).items()
                             if k != "per_disease"} for p in sc}
        return out

    def finalize(self, seconds: float) -> dict[str, Any]:
        """Load the best-by-validation weights and evaluate val/cal/test (thresholds fit on cal)."""
        best_path = self.ckpt_dir / "best.pt" if self.ckpt_dir else None
        if best_path and best_path.exists():
            self.model.load_state_dict(torch.load(best_path, map_location=self.device))
        scores = {p: score_partition(self.model, self.graph, self.ev[p], self.cfg.head, device=self.cfg.device)
                  for p in ("val", "cal", "test")}
        thr = H.fit_thresholds(scores["cal"], self.ev["cal"]) if self.ev["cal"].diseases else {}
        metrics = {p: H.evaluate(scores[p], self.ev[p], thresholds=thr, seed=self.cfg.seed, covariates=self.cov) for p in scores}
        return {"config": self.cfg.to_dict(), "history": self.history, "best": self.best,
                "pareto": self.pareto, "metrics": metrics, "thresholds": thr, "scores": scores,
                "epochs_run": self.epoch, "seconds": seconds,
                "n_params": sum(p.numel() for p in self.model.parameters())}


def run(graph: GraphData, cfg: TrainConfig, ckpt_dir: Path | str | None = None, *, resume: bool = False) -> dict[str, Any]:
    return Trainer(graph, cfg, ckpt_dir).fit(resume=resume)


def with_(cfg: TrainConfig, **kw: Any) -> TrainConfig:
    """``dataclasses.replace`` that also accepts ``neg_*`` shortcuts for nested ``NegConfig`` fields."""
    neg_kw = {k[4:]: kw.pop(k) for k in list(kw) if k.startswith("neg_")}
    out = replace(cfg, **kw)
    return replace(out, neg=replace(out.neg, **neg_kw)) if neg_kw else out


def summarize_for_json(res: Mapping[str, Any]) -> dict[str, Any]:
    """Drop bulky score tables and per-disease vectors so a run result is JSON-serialisable."""
    out = {k: v for k, v in res.items() if k != "scores"}
    out["metrics"] = {p: {k: v for k, v in m.items() if k != "per_disease"} for p, m in res["metrics"].items()}
    return json.loads(json.dumps(out, default=float))
