"""
auralens.compat.model
======================
The outfit-compatibility model — the ML centrepiece of Auralens.

Problem framing
---------------
Off-the-shelf CLIP knows a shirt looks like a shirt, but NOT whether *this*
shirt goes with *those* trousers. Compatibility is a learned relation, not a
similarity. We frame it as supervised metric learning over CLIP embeddings:

    - Each item has a frozen CLIP image embedding (d_clip).
    - A type-aware projection maps it into a compatibility space, conditioned on
      the item's category ("type"), because what makes a *top* compatible is not
      what makes *shoes* compatible. This is the type-aware embedding idea from
      the Polyvore compatibility literature (Vasileva et al., 2018).
    - Outfit compatibility = aggregated pairwise compatibility of its items in
      that space.

Why this is real ML depth (and not an API wrapper):
    - it is trained with a contrastive/margin objective on positive (real)
      vs negative (corrupted) outfits,
    - it is evaluated on the established Polyvore benchmarks (compatibility AUC
      and fill-in-the-blank accuracy),
    - it learns a representation that generalises to unseen items.

The model is intentionally small and CPU-trainable on modest data so it is
reproducible, but it scales directly to full Polyvore on a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# canonical garment types; index used to condition the projection
TYPES = ["top", "bottom", "shoes", "outerwear", "dress", "accessory", "bag", "hat", "unknown"]
TYPE_TO_IDX = {t: i for i, t in enumerate(TYPES)}


def type_index(category: str) -> int:
    return TYPE_TO_IDX.get(category, TYPE_TO_IDX["unknown"])


@dataclass
class CompatConfig:
    clip_dim: int = 512          # input CLIP embedding dim
    embed_dim: int = 128         # compatibility space dim
    n_types: int = len(TYPES)
    hidden: int = 256
    dropout: float = 0.1


class TypeAwareProjection(nn.Module):
    """Projects a frozen CLIP embedding into compatibility space, conditioned on
    the item type. Implemented as a shared trunk + per-type FiLM modulation, so
    types share structure but get specialised geometry."""

    def __init__(self, cfg: CompatConfig):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(cfg.clip_dim, cfg.hidden),
            nn.LayerNorm(cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        # per-type feature-wise modulation (FiLM): scale + shift
        self.gamma = nn.Embedding(cfg.n_types, cfg.hidden)
        self.beta = nn.Embedding(cfg.n_types, cfg.hidden)
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        self.head = nn.Linear(cfg.hidden, cfg.embed_dim)

    def forward(self, clip_emb: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        h = self.trunk(clip_emb)
        h = self.gamma(type_idx) * h + self.beta(type_idx)
        z = self.head(h)
        return F.normalize(z, dim=-1)


class CompatibilityModel(nn.Module):
    """Scores items and whole outfits in the learned compatibility space."""

    def __init__(self, cfg: Optional[CompatConfig] = None):
        super().__init__()
        self.cfg = cfg or CompatConfig()
        self.proj = TypeAwareProjection(self.cfg)

    def embed(self, clip_emb: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        return self.proj(clip_emb, type_idx)

    def pair_score(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Compatibility of two items = cosine in compat space (both normalised)."""
        return (z_a * z_b).sum(dim=-1)

    def outfit_score(self, z_items: torch.Tensor) -> torch.Tensor:
        """Outfit score = mean pairwise compatibility.
        z_items: (n_items, embed_dim) for a single outfit."""
        n = z_items.shape[0]
        if n < 2:
            return torch.tensor(0.0, device=z_items.device)
        sims = z_items @ z_items.t()
        iu = torch.triu_indices(n, n, offset=1, device=z_items.device)
        return sims[iu[0], iu[1]].mean()

    def score_outfit_raw(self, clip_embs: torch.Tensor, type_idxs: torch.Tensor) -> torch.Tensor:
        z = self.embed(clip_embs, type_idxs)
        return self.outfit_score(z)


def save_model(model: CompatibilityModel, path: str) -> None:
    torch.save({"state_dict": model.state_dict(), "cfg": model.cfg.__dict__}, path)


def load_model(path: str, map_location: str = "cpu") -> CompatibilityModel:
    ckpt = torch.load(path, map_location=map_location)
    model = CompatibilityModel(CompatConfig(**ckpt["cfg"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
