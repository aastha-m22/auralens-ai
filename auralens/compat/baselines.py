"""
auralens.compat.baselines
=========================
Baseline / ablation variants of the compatibility scorer. The point of an
ablation is to show that the design choices in the main model EARN their place,
not just that the model works. We compare four scorers of increasing capacity:

  1. RawCosine        — no learning at all. Outfit score = mean pairwise cosine
                        of the FROZEN CLIP embeddings. This is the "does training
                        even help?" floor.

  2. MLPProjection    — a plain MLP projection into compat space, NO type
                        conditioning. Isolates the value of *learning a
                        projection* vs. the value of *type-awareness*.

  3. TypeAware (main) — the shipped model: shared trunk + per-type FiLM
                        modulation. (Imported from model.py; listed here for the
                        ablation registry.)

If TypeAware > MLPProjection > RawCosine on FITB/AUC, the ablation tells a clean
story: learning helps, and type-awareness helps on top of that. If it doesn't,
that's an honest finding worth reporting too.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import CompatConfig, CompatibilityModel


class RawCosineModel(nn.Module):
    """No-learning baseline. Mirrors the CompatibilityModel interface so the
    same train/eval code runs, but embed() is identity and there are no params
    to train (training is a no-op that still produces valid metrics)."""

    def __init__(self, cfg: CompatConfig | None = None):
        super().__init__()
        self.cfg = cfg or CompatConfig()
        # a single dummy parameter so optimizers/checkpoints don't choke
        self._noop = nn.Parameter(torch.zeros(1), requires_grad=True)

    def embed(self, clip_emb: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        return F.normalize(clip_emb, dim=-1)

    def outfit_score(self, z_items: torch.Tensor) -> torch.Tensor:
        n = z_items.shape[0]
        if n < 2:
            return torch.tensor(0.0, device=z_items.device)
        sims = z_items @ z_items.t()
        iu = torch.triu_indices(n, n, offset=1, device=z_items.device)
        return sims[iu[0], iu[1]].mean() + 0.0 * self._noop.sum()

    def score_outfit_raw(self, clip_embs, type_idxs):
        return self.outfit_score(self.embed(clip_embs, type_idxs))


class MLPProjectionModel(nn.Module):
    """Learned projection WITHOUT type conditioning — the ablation of FiLM."""

    def __init__(self, cfg: CompatConfig | None = None):
        super().__init__()
        self.cfg = cfg or CompatConfig()
        self.proj = nn.Sequential(
            nn.Linear(self.cfg.clip_dim, self.cfg.hidden),
            nn.LayerNorm(self.cfg.hidden),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden, self.cfg.embed_dim),
        )

    def embed(self, clip_emb: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(clip_emb), dim=-1)

    def outfit_score(self, z_items: torch.Tensor) -> torch.Tensor:
        n = z_items.shape[0]
        if n < 2:
            return torch.tensor(0.0, device=z_items.device)
        sims = z_items @ z_items.t()
        iu = torch.triu_indices(n, n, offset=1, device=z_items.device)
        return sims[iu[0], iu[1]].mean()

    def score_outfit_raw(self, clip_embs, type_idxs):
        return self.outfit_score(self.embed(clip_embs, type_idxs))


# registry the ablation script iterates over
MODEL_REGISTRY = {
    "raw_cosine": RawCosineModel,
    "mlp_projection": MLPProjectionModel,
    "type_aware": CompatibilityModel,   # the shipped model
}
