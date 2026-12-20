"""Pure-PyTorch RotatE and ComplEx with batched scoring (M2.1).

Written directly in PyTorch (not PyKEEN) so per-relation losses, gradient norms, curriculum
negative sampling, and full optimizer/RNG checkpointing are first-class. Scores follow the
convention *higher = more plausible*; RotatE returns ``gamma - distance``.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class KGEModel(nn.Module):
    kind = "base"

    def __init__(self, n_entities: int, n_relations: int, dim: int) -> None:
        super().__init__()
        self.n_entities, self.n_relations, self.dim = n_entities, n_relations, dim

    # (..., 3) long -> (...) scores
    def score_triples(self, triples: torch.Tensor) -> torch.Tensor:
        return self.score(triples[..., 0], triples[..., 1], triples[..., 2])

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    @torch.no_grad()
    def score_drugs(self, drug_ids: torch.Tensor, rel: int, disease: int, chunk: int = 65536) -> torch.Tensor:
        """Scores of ``(drug, rel, disease)`` for every drug id (1-D)."""
        out = []
        for s in range(0, len(drug_ids), chunk):
            d = drug_ids[s : s + chunk]
            out.append(self.score(d, torch.full_like(d, rel), torch.full_like(d, disease)))
        return torch.cat(out) if out else torch.empty(0)

    def entity_weight(self) -> torch.Tensor:
        return self.ent.weight

    def regularizer(self, triples: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=triples.device)


class RotatE(KGEModel):
    kind = "rotate"

    def __init__(self, n_entities: int, n_relations: int, dim: int = 128, gamma: float = 9.0) -> None:
        super().__init__(n_entities, n_relations, dim)
        self.gamma = gamma
        self.ent = nn.Embedding(n_entities, 2 * dim)
        self.rel = nn.Embedding(n_relations, dim)
        bound = (gamma + 2.0) / dim
        nn.init.uniform_(self.ent.weight, -bound, bound)
        nn.init.uniform_(self.rel.weight, -math.pi, math.pi)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        hr, hi = self.ent(h).chunk(2, dim=-1)
        tr, ti = self.ent(t).chunk(2, dim=-1)
        phase = self.rel(r)
        rr, ri = torch.cos(phase), torch.sin(phase)
        re = hr * rr - hi * ri - tr
        im = hr * ri + hi * rr - ti
        return self.gamma - torch.sqrt(re * re + im * im + 1e-12).sum(dim=-1)


class ComplEx(KGEModel):
    kind = "complex"

    def __init__(self, n_entities: int, n_relations: int, dim: int = 128, reg: float = 1e-3) -> None:
        super().__init__(n_entities, n_relations, dim)
        self.reg = reg
        self.ent = nn.Embedding(n_entities, 2 * dim)
        self.rel = nn.Embedding(n_relations, 2 * dim)
        nn.init.normal_(self.ent.weight, std=0.1)
        nn.init.normal_(self.rel.weight, std=0.1)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        hr, hi = self.ent(h).chunk(2, dim=-1)
        tr, ti = self.ent(t).chunk(2, dim=-1)
        rr, ri = self.rel(r).chunk(2, dim=-1)
        return (hr * rr * tr + hr * ri * ti + hi * rr * ti - hi * ri * tr).sum(dim=-1)

    def regularizer(self, triples: torch.Tensor) -> torch.Tensor:
        h, r, t = triples[..., 0], triples[..., 1], triples[..., 2]
        parts = [self.ent(h), self.rel(r), self.ent(t)]
        return self.reg * sum((p**2).sum(dim=-1).mean() for p in parts)


def make_model(kind: str, n_entities: int, n_relations: int, dim: int, gamma: float = 9.0) -> KGEModel:
    if kind == "rotate":
        return RotatE(n_entities, n_relations, dim, gamma)
    if kind == "complex":
        return ComplEx(n_entities, n_relations, dim)
    raise ValueError(f"unknown KGE model {kind!r}; expected 'rotate' or 'complex'")
