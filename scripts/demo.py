"""
scripts/demo.py
===============
Self-contained demonstration of the Phase-1 retrieval engine — runs fully
offline with the hash backend (no model weights needed). Generates a small
synthetic catalog, indexes it, runs visual search / similar-items / outfit
assembly, and prints retrieval metrics.

    AURALENS_EMBED_BACKEND=hash python scripts/demo.py

With real CLIP (AURALENS_EMBED_BACKEND=clip) the same script demonstrates
genuine semantic retrieval, including text search.
"""
from __future__ import annotations

import os
import numpy as np
import cv2

from auralens.core import (
    get_embedder, VectorIndex, Item,
    visual_search, similar_items, suggest_outfit, evaluate_retrieval,
)

CATS = ["top", "bottom", "shoes", "outerwear", "dress"]
COLORS = {"red": (200, 40, 40), "blue": (40, 60, 200), "green": (40, 160, 80),
          "black": (25, 25, 25), "cream": (235, 225, 200)}


def make_catalog():
    rng = np.random.RandomState(0)
    items, imgs = [], []
    for cat in CATS:
        for name, rgb in COLORS.items():
            img = np.full((128, 128, 3), rgb, np.uint8)
            noise = rng.randint(-12, 12, (128, 128, 3))
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            items.append(Item(id=f"{cat}-{name}", category=cat, title=f"{name} {cat}", source="catalog"))
            imgs.append(img)
    return items, imgs


def main():
    emb = get_embedder()
    print(f"\nBackend: {emb.name}  (dim={emb.dim})")
    if emb.name == "hash":
        print("NOTE: hash backend is an offline pipeline stub, not ML. "
              "Run with AURALENS_EMBED_BACKEND=clip for real semantic retrieval.\n")

    items, imgs = make_catalog()
    idx = VectorIndex(dim=emb.dim)
    idx.add(emb.embed_images(imgs), items)
    print(f"Indexed {len(idx)} items across {len(CATS)} categories.\n")

    print("More-like-this  (query: shoes-blue):")
    for h in similar_items(idx, "shoes-blue", k=4):
        print(f"   {h.item.id:16s}  cos={h.score:.3f}")

    print("\nOutfit suggestion  (anchor: top-black):")
    out = suggest_outfit(idx, emb, anchor_item_id="top-black")
    if out:
        print("   " + " + ".join(f"{i.category}:{i.id.split('-')[1]}" for i in out.items))
        print(f"   v0 coherence score: {out.score}")

    # retrieval metrics — relevance defined as same colour across categories
    def relevance(qid):
        c = qid.split("-")[1]
        return {it.id for it in items if it.id.split("-")[1] == c and it.id != qid}

    qvecs = {it.id: idx.get_vector(it.id) for it in items}
    m = evaluate_retrieval(idx, qvecs, relevance, ks=(1, 5, 10))
    print("\nRetrieval evaluation  (relevance = same colour):")
    for k, v in m.items():
        print(f"   {k:12s} {v}")
    print()


if __name__ == "__main__":
    main()
