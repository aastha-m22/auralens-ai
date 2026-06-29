"""
auralens.compat.train
=====================
Training the compatibility model with a margin-ranking objective:

    for each (positive outfit, corrupted outfit) pair, the positive's outfit
    score should exceed the corrupted one by at least a margin.

    loss = mean( max(0, margin - (score_pos - score_neg)) )

This is contrastive/metric learning: the model learns a projection in which
items from genuinely-compatible outfits cluster along a shared style direction,
while corrupted items (right type, wrong style) are pushed apart. It generalises
to unseen items because it learns the *relation*, not memorised pairs.

Reproducible: seeded, config-driven, logs metrics per epoch. Optional Weights &
Biases tracking if AURALENS_WANDB=1 and wandb is installed.
"""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import PolyvoreData, Outfit, split_outfits
from .model import CompatibilityModel, CompatConfig, type_index
from .evaluate import evaluate

log = logging.getLogger("auralens.compat.train")


@dataclass
class TrainConfig:
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    margin: float = 0.2
    batch_outfits: int = 64
    val_frac: float = 0.2
    seed: int = 0
    embed_dim: int = 128


def _set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def _corrupt(outfit: Outfit, data: PolyvoreData, rng: random.Random) -> Optional[List[str]]:
    """Make a hard negative: swap one item for a same-type item from another outfit."""
    ids = list(outfit.item_ids)
    pos = rng.randrange(len(ids))
    t = data.meta[ids[pos]].category
    pool = [iid for iid, m in data.meta.items() if m.category == t and iid not in ids]
    if not pool:
        return None
    ids[pos] = rng.choice(pool)
    return ids


def _outfit_score_batch(model, data, id_lists, device):
    """Score a list of outfits (variable length) -> tensor of scores."""
    scores = []
    for ids in id_lists:
        ids = [i for i in ids if i in data.embeddings]
        if len(ids) < 2:
            scores.append(torch.tensor(0.0, device=device)); continue
        e = torch.from_numpy(np.stack([data.embeddings[i] for i in ids])).float().to(device)
        t = torch.tensor([type_index(data.meta[i].category) for i in ids],
                         dtype=torch.long, device=device)
        scores.append(model.score_outfit_raw(e, t))
    return torch.stack(scores)


def train(data: PolyvoreData, cfg: Optional[TrainConfig] = None,
          device: str = "cpu", out_path: str = "./data/compat_model.pt") -> dict:
    cfg = cfg or TrainConfig()
    _set_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    train_idx, val_idx = split_outfits(data, cfg.val_frac, cfg.seed)
    train_outfits = [data.outfits[i] for i in train_idx]
    # validation data view (reuse same embeddings/meta; restrict eval to its own splits)
    val_data = PolyvoreData(embeddings=data.embeddings, meta=data.meta,
                            outfits=[data.outfits[i] for i in val_idx],
                            compat_pairs=data.compat_pairs, fitb=data.fitb, dim=data.dim)

    model = CompatibilityModel(CompatConfig(clip_dim=data.dim, embed_dim=cfg.embed_dim)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    wandb = None
    if os.getenv("AURALENS_WANDB") == "1":
        try:
            import wandb as _w; wandb = _w
            wandb.init(project="auralens-compat", config={**cfg.__dict__, "dim": data.dim})
        except Exception as e:
            log.warning("wandb unavailable: %s", e)

    best = {"fitb_acc": -1}
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        rng.shuffle(train_outfits)
        losses = []
        for i in range(0, len(train_outfits), cfg.batch_outfits):
            batch = train_outfits[i:i + cfg.batch_outfits]
            pos_ids = [list(o.item_ids) for o in batch]
            neg_ids, keep = [], []
            for j, o in enumerate(batch):
                c = _corrupt(o, data, rng)
                if c is not None:
                    neg_ids.append(c); keep.append(j)
            if not neg_ids:
                continue
            pos_ids = [pos_ids[j] for j in keep]
            s_pos = _outfit_score_batch(model, data, pos_ids, device)
            s_neg = _outfit_score_batch(model, data, neg_ids, device)
            loss = torch.clamp(cfg.margin - (s_pos - s_neg), min=0).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())

        metrics = evaluate(model, val_data, device)
        row = {"epoch": epoch, "loss": round(float(np.mean(losses)) if losses else 0.0, 4), **metrics}
        history.append(row)
        log.info("epoch %2d | loss %.4f | compat_auc %.4f | fitb_acc %.4f",
                 epoch, row["loss"], metrics["compat_auc"], metrics["fitb_acc"])
        if wandb:
            wandb.log(row)
        if metrics["fitb_acc"] > best["fitb_acc"]:
            best = {**metrics, "epoch": epoch}
            from .model import save_model
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            save_model(model, out_path)

    log.info("best: epoch %s | compat_auc %.4f | fitb_acc %.4f",
             best.get("epoch"), best.get("compat_auc", 0), best.get("fitb_acc", 0))
    if wandb:
        wandb.finish()
    return {"best": best, "history": history, "model_path": out_path}
