"""
auralens.core.styling
======================
Styling operations built ON TOP of the retrieval engine. Everything here is a
vector operation — no hand-authored "intelligence", just embeddings + search.

Honesty note: `suggest_outfit` here uses a transparent v0 compatibility score
(embedding similarity within sensible category structure). This is a PLACEHOLDER
for the Phase-3 deliverable: a compatibility model fine-tuned on Polyvore that
actually learns what goes together. The interface (`compatibility_score`,
`suggest_outfit`) is designed so the learned model drops in without changing
callers. We label it as v0 everywhere so it is never mistaken for the trained
model.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .embeddings import Embedder
from .index import Item, SearchHit, VectorIndex

log = logging.getLogger("auralens.styling")

# canonical slots an outfit is built from
OUTFIT_SLOTS = ["top", "bottom", "shoes", "outerwear"]
DRESS_SLOTS = ["dress", "shoes", "outerwear"]


@dataclass
class Outfit:
    items: List[Item]
    score: float
    rationale: str


def visual_search(index: VectorIndex, embedder: Embedder, image,
                  k: int = 10, category: Optional[str] = None) -> List[SearchHit]:
    """Find items that look like the query image."""
    q = embedder.embed_image(image)
    return index.search(q, k=k, category=category)


def text_search(index: VectorIndex, embedder: Embedder, query: str,
                k: int = 10, category: Optional[str] = None) -> List[SearchHit]:
    """Find items from a natural-language description (e.g. 'white linen shirt').
    Only meaningful with the CLIP backend's joint image-text space."""
    q = embedder.embed_text(query)
    return index.search(q, k=k, category=category)


def similar_items(index: VectorIndex, item_id: str, k: int = 8) -> List[SearchHit]:
    """More-like-this for an item already in the index."""
    vec = index.get_vector(item_id)
    if vec is None:
        return []
    return index.search(vec, k=k + 1, exclude_ids={item_id})[:k]


def compatibility_score(vecs: List[np.ndarray], types: Optional[List[str]] = None,
                        model=None) -> float:
    """Outfit compatibility.

    If a trained CompatibilityModel is provided (Phase 3), it scores the outfit
    in the learned compatibility space. Otherwise it falls back to the v0
    coherence heuristic (mean pairwise cosine in CLIP space). Same interface
    either way, so callers don't change when the model is trained.
    """
    if len(vecs) < 2:
        return 0.0
    if model is not None and types is not None:
        import torch
        from auralens.compat.model import type_index
        e = torch.from_numpy(np.stack(vecs)).float()
        t = torch.tensor([type_index(c) for c in types], dtype=torch.long)
        with torch.no_grad():
            raw = float(model.score_outfit_raw(e, t).item())
        return float(np.clip(0.5 + raw * 0.5, 0, 1))
    # v0 heuristic fallback
    V = np.stack([v / (np.linalg.norm(v) + 1e-9) for v in vecs])
    sims = V @ V.T
    iu = np.triu_indices(len(vecs), k=1)
    coherence = float(sims[iu].mean())
    return float(np.clip(0.5 + coherence * 0.5, 0, 1))


def suggest_outfit(index: VectorIndex, embedder: Embedder,
                   anchor_item_id: Optional[str] = None,
                   prefer_text: Optional[str] = None,
                   k_per_slot: int = 5,
                   model=None) -> Optional[Outfit]:
    """Assemble an outfit from items in the index.

    Strategy: pick an anchor (a given item, or the best match to a text prompt),
    then for each remaining slot retrieve candidates and greedily choose the one
    that maximizes the compatibility score with what's chosen so far. If `model`
    (a trained CompatibilityModel) is given, scoring uses the learned space;
    otherwise the v0 heuristic.
    """
    by_cat: Dict[str, List[Item]] = {}
    for it in index.items:
        by_cat.setdefault(it.category, []).append(it)
    if not by_cat:
        return None

    if anchor_item_id:
        anchor_vec = index.get_vector(anchor_item_id)
        anchor_item = next((it for it in index.items if it.id == anchor_item_id), None)
    elif prefer_text:
        hits = text_search(index, embedder, prefer_text, k=1)
        if not hits:
            return None
        anchor_item = hits[0].item
        anchor_vec = index.get_vector(anchor_item.id)
    else:
        anchor_item = index.items[0]
        anchor_vec = index.get_vector(anchor_item.id)

    if anchor_vec is None or anchor_item is None:
        return None

    slots = DRESS_SLOTS if anchor_item.category == "dress" else OUTFIT_SLOTS
    chosen = [anchor_item]
    chosen_vecs = [anchor_vec]
    chosen_types = [anchor_item.category]

    for slot in slots:
        if slot == anchor_item.category or slot not in by_cat:
            continue
        centroid = np.mean(chosen_vecs, axis=0)
        cands = index.search(centroid, k=k_per_slot, category=slot,
                             exclude_ids={c.id for c in chosen})
        best, best_score, best_vec = None, -1.0, None
        for hit in cands:
            v = index.get_vector(hit.item.id)
            s = compatibility_score(chosen_vecs + [v], chosen_types + [slot], model=model)
            if s > best_score:
                best, best_score, best_vec = hit.item, s, v
        if best is not None:
            chosen.append(best); chosen_vecs.append(best_vec); chosen_types.append(slot)

    final_score = compatibility_score(chosen_vecs, chosen_types, model=model)
    names = ", ".join(c.category for c in chosen)
    engine = "learned compatibility model" if model is not None else "v0 coherence heuristic"
    rationale = (f"Built around your {anchor_item.category} by retrieving compatible "
                 f"pieces per slot ({names}). Compatibility {final_score:.2f} "
                 f"via the {engine}.")
    return Outfit(items=chosen, score=round(final_score, 3), rationale=rationale)


def score_outfit_by_ids(index: VectorIndex, item_ids: List[str], model=None) -> dict:
    """Score an explicit set of item ids as an outfit (for the interactive builder).
    Returns the score plus per-item contribution so the UI can show which piece
    is helping or hurting the look."""
    items, vecs, types = [], [], []
    for iid in item_ids:
        it = next((x for x in index.items if x.id == iid), None)
        v = index.get_vector(iid)
        if it is None or v is None:
            continue
        items.append(it); vecs.append(v); types.append(it.category)
    if len(vecs) < 2:
        return {"score": 0.0, "contributions": {}}
    total = compatibility_score(vecs, types, model=model)
    # leave-one-out: how much does each item change the score?
    contributions = {}
    for i in range(len(vecs)):
        rest_v = [v for j, v in enumerate(vecs) if j != i]
        rest_t = [t for j, t in enumerate(types) if j != i]
        without = compatibility_score(rest_v, rest_t, model=model) if len(rest_v) >= 2 else total
        contributions[items[i].id] = round(total - without, 3)
    return {"score": round(total, 3), "contributions": contributions}


def rank_slot_candidates(index: VectorIndex, fixed_ids: List[str], slot: str,
                         model=None, k: int = 24) -> List[dict]:
    """For a partially-built outfit, rank every candidate item in `slot` by the
    outfit score it would produce. Powers instant swap previews in the UI."""
    fixed_vecs, fixed_types = [], []
    for iid in fixed_ids:
        v = index.get_vector(iid)
        it = next((x for x in index.items if x.id == iid), None)
        if v is not None and it is not None:
            fixed_vecs.append(v); fixed_types.append(it.category)
    cands = [it for it in index.items if it.category == slot and it.id not in set(fixed_ids)]
    ranked = []
    for it in cands:
        v = index.get_vector(it.id)
        if v is None:
            continue
        s = compatibility_score(fixed_vecs + [v], fixed_types + [slot], model=model)
        ranked.append({"id": it.id, "category": it.category, "title": it.title, "score": round(s, 3)})
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked[:k]
