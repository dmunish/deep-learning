"""Negative sampling strategies for the negative-sampling-paradox grid (M2.3 / M2.4).

Strategies (``NegConfig.strategy``), applied to the *indication* stream:

* ``uniform``  - type-constrained corruption (a random drug or disease replaces one side).
* ``contra``   - Phase 1 anchor: a fraction ``alpha`` of negatives are known *train*
  contraindications re-labelled as ``(drug, INDICATION, disease)`` negatives.
* ``degree``   - Comic-style: ``alpha`` of negatives are corrupted with entities drawn
  proportionally to ``degree**0.75``.
* ``pu``       - PU-style selective sampling: ``alpha`` of negatives are drawn from an
  over-sampled candidate pool after discarding the candidates the *current model* finds most
  plausible (probable unlabelled positives).

``alpha`` follows ``constant`` or the ``curriculum`` schedule ``alpha(e) = alpha_max * min(1,
e / ramp_epochs)``. ``resample="static"`` fixes each positive's hard negatives once at
initialisation; ``"dynamic"`` redraws them every step. All randomness comes from one seeded
``torch.Generator`` whose state is checkpointed, so a resumed run is bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

STRATEGIES = ("uniform", "contra", "degree", "pu")
SCHEDULES = ("constant", "curriculum")
RESAMPLE = ("static", "dynamic")


@dataclass(frozen=True)
class NegConfig:
    strategy: str = "uniform"
    alpha: float = 0.5  # hard fraction (alpha_max under a curriculum)
    schedule: str = "constant"
    ramp_epochs: int = 10
    resample: str = "dynamic"
    pu_discard: float = 0.2
    degree_power: float = 0.75

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if self.schedule not in SCHEDULES or self.resample not in RESAMPLE:
            raise ValueError("bad schedule/resample")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")

    def alpha_at(self, epoch: int) -> float:
        if self.strategy == "uniform":
            return 0.0
        if self.schedule == "constant":
            return self.alpha
        return self.alpha * min(1.0, epoch / max(1, self.ramp_epochs))


class NegativeSampler:
    def __init__(
        self,
        *,
        drug_ids: torch.Tensor,
        disease_ids: torch.Tensor,
        all_entities: torch.Tensor,
        degree: torch.Tensor,
        contra_pairs: torch.Tensor,  # (K, 2) (drug, disease) train contraindications
        n_ind: int,
        n_neg: int,
        cfg: NegConfig,
        seed: int,
    ) -> None:
        self.cfg = cfg
        self.drugs, self.diseases, self.entities = drug_ids, disease_ids, all_entities
        self.contra_pairs = contra_pairs
        self.n_neg = n_neg
        self.gen = torch.Generator().manual_seed(seed)
        d = degree.float().clamp(min=1.0) ** cfg.degree_power
        self.w_drug, self.w_dis = d[drug_ids], d[disease_ids]
        # static hard negatives: one fixed row of pair indices per indication positive
        self.static_idx: torch.Tensor | None = None
        if cfg.strategy == "contra" and cfg.resample == "static" and len(contra_pairs) and n_ind:
            self.static_idx = torch.randint(0, len(contra_pairs), (n_ind, n_neg), generator=self.gen)

    # ------------------------------------------------------------------ state
    def state(self) -> dict[str, Any]:
        return {"gen": self.gen.get_state(), "static_idx": self.static_idx}

    def load_state(self, s: dict[str, Any]) -> None:
        self.gen.set_state(s["gen"].cpu())
        self.static_idx = s["static_idx"].cpu() if s["static_idx"] is not None else None

    # ------------------------------------------------------------------ helpers
    def _pick(self, pool: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        return pool[torch.randint(0, len(pool), shape, generator=self.gen)]

    def _uniform(self, pos: torch.Tensor, head_pool: torch.Tensor, tail_pool: torch.Tensor, n: int) -> torch.Tensor:
        b = pos.shape[0]
        neg = pos[:, None, :].repeat(1, n, 1)
        corrupt_head = torch.rand(b, n, generator=self.gen) < 0.5
        neg[..., 0] = torch.where(corrupt_head, self._pick(head_pool, (b, n)), neg[..., 0])
        neg[..., 2] = torch.where(~corrupt_head, self._pick(tail_pool, (b, n)), neg[..., 2])
        return neg

    # ------------------------------------------------------------------ public API
    def background(self, pos: torch.Tensor) -> torch.Tensor:
        return self._uniform(pos, self.entities, self.entities, self.n_neg)

    def contra_stream(self, pos: torch.Tensor) -> torch.Tensor:
        return self._uniform(pos, self.drugs, self.diseases, self.n_neg)

    def indication(
        self, pos: torch.Tensor, idx: torch.Tensor, epoch: int, model: Any | None = None
    ) -> torch.Tensor:
        """Negatives for indication positives ``pos`` (B,3); ``idx`` are their ids in the train list."""
        n = self.n_neg
        neg = self._uniform(pos, self.drugs, self.diseases, n)
        k = int(round(self.cfg.alpha_at(epoch) * n))
        if k == 0 or self.cfg.strategy == "uniform":
            return neg
        b = pos.shape[0]
        rel = pos[:, 1:2]
        if self.cfg.strategy == "contra":
            if len(self.contra_pairs) == 0:
                return neg
            if self.static_idx is not None:
                sel = self.static_idx[idx][:, :k]
            else:
                sel = torch.randint(0, len(self.contra_pairs), (b, k), generator=self.gen)
            pairs = self.contra_pairs[sel]  # (B, k, 2)
            neg[:, :k, 0], neg[:, :k, 2] = pairs[..., 0], pairs[..., 1]
            neg[:, :k, 1] = rel
        elif self.cfg.strategy == "degree":
            head = torch.rand(b, k, generator=self.gen) < 0.5
            dh = self.drugs[torch.multinomial(self.w_drug, b * k, True, generator=self.gen)].view(b, k)
            dt = self.diseases[torch.multinomial(self.w_dis, b * k, True, generator=self.gen)].view(b, k)
            neg[:, :k, 0] = torch.where(head, dh, pos[:, 0:1].expand(b, k))
            neg[:, :k, 2] = torch.where(~head, dt, pos[:, 2:3].expand(b, k))
        elif self.cfg.strategy == "pu":
            m = 2 * k
            cand = self._uniform(pos, self.drugs, self.diseases, m)
            if model is not None:
                with torch.no_grad():
                    params = list(model.parameters()) if hasattr(model, "parameters") else []
                    dev = params[0].device if params else cand.device
                    s = model.score_triples(cand.to(dev)).cpu()  # (B, m)
                keep = max(k, int(round(m * (1.0 - self.cfg.pu_discard))))
                order = torch.argsort(s, dim=1)[:, :keep]  # drop the most plausible candidates
                pool = torch.gather(cand, 1, order[..., None].expand(-1, -1, 3))
            else:
                pool = cand
            pick = torch.stack([torch.randperm(pool.shape[1], generator=self.gen)[:k] for _ in range(b)])
            neg[:, :k, :] = torch.gather(pool, 1, pick[..., None].expand(-1, -1, 3))
        return neg
