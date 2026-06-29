"""
auralens.compat.evaluate
========================
The two established Polyvore compatibility benchmarks. These are the numbers
that go on a resume/README and that a reviewer recognises.

  - Compatibility AUC : treat each (positive outfit, corrupted outfit) set as a
    binary problem; the model's outfit_score should rank real outfits above
    corrupted ones. Reported as ROC-AUC over all labelled sets.

  - Fill-in-the-blank (FITB) accuracy : given an incomplete outfit and 4
    candidate items, does the highest-scoring completion match the true item?
    Random baseline = 25%.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from .data import PolyvoreData
from .model import CompatibilityModel, type_index


def _emb_tensor(data: PolyvoreData, ids: List[str], device) -> torch.Tensor:
    arr = np.stack([data.embeddings[i] for i in ids])
    return torch.from_numpy(arr).float().to(device)


def _type_tensor(data: PolyvoreData, ids: List[str], device) -> torch.Tensor:
    return torch.tensor([type_index(data.meta[i].category) for i in ids],
                        dtype=torch.long, device=device)


@torch.no_grad()
def score_outfit(model: CompatibilityModel, data: PolyvoreData, ids: List[str], device="cpu") -> float:
    if len(ids) < 2:
        return 0.0
    e = _emb_tensor(data, ids, device)
    t = _type_tensor(data, ids, device)
    return float(model.score_outfit_raw(e, t).item())


def roc_auc(labels: List[int], scores: List[float]) -> float:
    """ROC-AUC via the rank statistic (no sklearn dependency)."""
    labels = np.asarray(labels); scores = np.asarray(scores)
    pos = scores[labels == 1]; neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = scores.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sum_rank = np.zeros(len(counts)); np.add.at(sum_rank, inv, ranks)
    ranks = (sum_rank / counts)[inv]
    auc = (ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return float(auc)


@torch.no_grad()
def compatibility_auc(model: CompatibilityModel, data: PolyvoreData, device="cpu") -> float:
    if not data.compat_pairs:
        return 0.5
    labels, scores = [], []
    for label, ids in data.compat_pairs:
        ids = [i for i in ids if i in data.embeddings]
        if len(ids) < 2:
            continue
        labels.append(label)
        scores.append(score_outfit(model, data, ids, device))
    return roc_auc(labels, scores)


@torch.no_grad()
def fitb_accuracy(model: CompatibilityModel, data: PolyvoreData, device="cpu") -> float:
    if not data.fitb:
        return 0.0
    correct = 0; total = 0
    for q in data.fitb:
        ctx = [i for i in q.context_ids if i in data.embeddings]
        if len(ctx) < 1:
            continue
        best_i, best_s = -1, -1e9
        for ci, cand in enumerate(q.candidate_ids):
            if cand not in data.embeddings:
                continue
            s = score_outfit(model, data, ctx + [cand], device)
            if s > best_s:
                best_s, best_i = s, ci
        if best_i == q.answer_index:
            correct += 1
        total += 1
    return correct / total if total else 0.0


def evaluate(model: CompatibilityModel, data: PolyvoreData, device="cpu") -> Dict[str, float]:
    model.eval()
    return {
        "compat_auc": round(compatibility_auc(model, data, device), 4),
        "fitb_acc": round(fitb_accuracy(model, data, device), 4),
        "n_compat": len(data.compat_pairs),
        "n_fitb": len(data.fitb),
    }
