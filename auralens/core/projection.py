"""
auralens.core.projection
========================
2D projection of item embeddings for the interactive embedding-space map.

Why this exists: the map makes the learned representation *visible*. We can
project either:
  - the raw CLIP space (where items sit by visual appearance), or
  - the learned COMPATIBILITY space (the model's projection, where items that
    go together should cluster) — this is the compelling view, because it shows
    what training actually reorganised.

Reduction is PCA (deterministic, dependency-free, explainable). We report the
variance explained by the 2 components so the view is honest about how much
structure it captures. Coordinates are scaled to a stable [0,1] box for the UI.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def pca_2d(X: np.ndarray):
    """Return (coords Nx2, explained_variance_ratio[2]). Deterministic."""
    Xc = X - X.mean(axis=0, keepdims=True)
    # SVD-based PCA
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:2]                       # (2, d)
    coords = Xc @ comps.T                # (N, 2)
    var = (S ** 2) / (S ** 2).sum()
    return coords, var[:2]


def _to_unit_box(coords: np.ndarray) -> np.ndarray:
    lo = coords.min(axis=0, keepdims=True)
    hi = coords.max(axis=0, keepdims=True)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return (coords - lo) / span


def project_index(index, model=None, space: str = "compat") -> Dict:
    """Project all indexed items to 2D.

    space="compat" projects through the trained compatibility model (if given);
    space="clip" projects the raw embeddings. Falls back to raw if no model.
    """
    items = index.items
    if not items:
        return {"points": [], "explained_variance": [0, 0], "space": space}

    raw = np.stack([index.get_vector(it.id) for it in items]).astype("float32")

    used_space = space
    if space == "compat" and model is not None:
        import torch
        from auralens.compat.model import type_index
        t = torch.tensor([type_index(it.category) for it in items], dtype=torch.long)
        with torch.no_grad():
            Z = model.embed(torch.from_numpy(raw).float(), t).cpu().numpy()
        X = Z
    else:
        used_space = "clip"
        X = raw

    coords, var = pca_2d(X)
    coords = _to_unit_box(coords)
    points = []
    for it, (x, y) in zip(items, coords):
        points.append({
            "id": it.id, "category": it.category, "title": it.title,
            "image_path": getattr(it, "image_path", ""),
            "x": round(float(x), 4), "y": round(float(y), 4),
        })
    return {"points": points,
            "explained_variance": [round(float(var[0]), 3), round(float(var[1]), 3)],
            "space": used_space}
