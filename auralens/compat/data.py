"""
auralens.compat.data
====================
Data layer for compatibility training and evaluation.

It speaks the Polyvore format (the standard outfit-compatibility dataset,
Vasileva et al. 2018) so that real Polyvore drops in directly:

    polyvore/
      images/<item_id>.jpg
      polyvore_item_metadata.json     # item_id -> {category, title, ...}
      <split>.json                    # list of outfits: [{set_id, items:[{item_id, ...}]}]
      compatibility_<split>.txt       # label  item1 item2 ...   (1=compatible)
      fill_in_blank_<split>.json      # {question:[items], answers:[...], blank_position}

Because the real images + CLIP weights can't be fetched in every environment,
this module ALSO provides `make_synthetic_polyvore()` which emits the identical
in-memory structures with deterministic fake CLIP embeddings that contain a
learnable compatibility signal. That lets the full train/eval pipeline be
exercised and tested offline; on your machine you point `PolyvoreData.from_dir`
at the real download and nothing else changes.

Embeddings: we operate on PRE-COMPUTED CLIP embeddings (one vector per item),
not raw images, so training is fast and decoupled from the encoder. A helper
`embed_polyvore_images` (in scripts/) produces them from real images.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("auralens.compat.data")


@dataclass
class ItemMeta:
    item_id: str
    category: str
    title: str = ""


@dataclass
class Outfit:
    set_id: str
    item_ids: List[str]


@dataclass
class FITBQuestion:
    """Fill-in-the-blank: given an incomplete outfit, pick the compatible item."""
    context_ids: List[str]
    candidate_ids: List[str]
    answer_index: int          # index into candidate_ids of the correct item


@dataclass
class PolyvoreData:
    embeddings: Dict[str, np.ndarray]      # item_id -> CLIP embedding (d,)
    meta: Dict[str, ItemMeta]              # item_id -> metadata
    outfits: List[Outfit]                  # positive (real) outfits
    compat_pairs: List[Tuple[int, List[str]]] = field(default_factory=list)  # (label, item_ids)
    fitb: List[FITBQuestion] = field(default_factory=list)
    dim: int = 512

    # ---------- real Polyvore loader ----------
    @classmethod
    def from_dir(cls, root: str, split: str, embeddings_path: str) -> "PolyvoreData":
        root = Path(root)
        emb = np.load(embeddings_path, allow_pickle=True).item()  # {item_id: vec}
        meta_raw = json.loads((root / "polyvore_item_metadata.json").read_text())
        meta = {iid: ItemMeta(iid, m.get("semantic_category", m.get("category", "unknown")),
                              m.get("title", "")) for iid, m in meta_raw.items()}
        outfits = []
        for o in json.loads((root / f"{split}.json").read_text()):
            ids = [it["item_id"] for it in o["items"]]
            outfits.append(Outfit(str(o.get("set_id", len(outfits))), ids))
        data = cls(embeddings=emb, meta=meta, outfits=outfits,
                   dim=len(next(iter(emb.values()))))
        # optional benchmark files
        cf = root / f"compatibility_{split}.txt"
        if cf.exists():
            for line in cf.read_text().splitlines():
                parts = line.split()
                if parts:
                    data.compat_pairs.append((int(parts[0]), parts[1:]))
        ff = root / f"fill_in_blank_{split}.json"
        if ff.exists():
            for q in json.loads(ff.read_text()):
                data.fitb.append(FITBQuestion(q["question"], q["answers"], q["blank_position"]))
        log.info("loaded %s: %d items, %d outfits, %d compat pairs, %d FITB",
                 split, len(meta), len(outfits), len(data.compat_pairs), len(data.fitb))
        return data


# --------------------------------------------------------------------------- #
#  Synthetic Polyvore — identical structure, learnable signal, fully offline
# --------------------------------------------------------------------------- #
def make_synthetic_polyvore(
    n_outfits: int = 600,
    dim: int = 512,
    n_style_clusters: int = 6,
    seed: int = 0,
    hard: bool = False,
) -> PolyvoreData:
    """Generate a Polyvore-shaped dataset with a REAL, learnable compatibility
    rule: every outfit is drawn from a latent 'style cluster', and an item's
    embedding = style-cluster centroid + type offset + noise. Compatible items
    therefore share a latent style direction the model must learn to recover.
    Negatives are built by swapping in an item from a different style cluster.

    hard=True makes the task NON-trivial for raw cosine: each garment type
    expresses the shared style through a DIFFERENT linear transform (a per-type
    rotation of the style direction) plus heavier noise. Two compatible items
    then look dissimilar in raw CLIP space, but a TYPE-AWARE projection can undo
    the per-type rotation and recover the shared style — so the ablation shows
    type-awareness > plain MLP > raw cosine, as intended. (Linear mode, hard=
    False, is cleanly separable and good for fast pipeline checks.)
    """
    rng = np.random.RandomState(seed)
    types = ["top", "bottom", "shoes", "outerwear"]

    style_dirs = rng.randn(n_style_clusters, dim).astype("float32")
    style_dirs /= np.linalg.norm(style_dirs, axis=1, keepdims=True)
    type_offsets = rng.randn(len(types), dim).astype("float32") * 0.15

    # per-type linear transforms; identity-ish in easy mode, real rotations in hard
    type_transforms = []
    for _ in types:
        if hard:
            # random rotation-like matrix (orthogonal) so the style is encoded
            # differently per type — raw cosine across types breaks down
            A = rng.randn(dim, dim).astype("float32")
            Q, _ = np.linalg.qr(A)
            type_transforms.append(Q)
        else:
            type_transforms.append(np.eye(dim, dtype="float32"))

    if hard:
        STYLE_W, TYPE_W, NOISE_W = 1.0, 0.15, 0.45
    else:
        STYLE_W, TYPE_W, NOISE_W = 1.0, 0.15, 0.10

    embeddings: Dict[str, np.ndarray] = {}
    meta: Dict[str, ItemMeta] = {}
    outfits: List[Outfit] = []
    item_by_style_type: Dict[Tuple[int, str], List[str]] = {}

    counter = 0
    for o in range(n_outfits):
        style = rng.randint(n_style_clusters)
        ids = []
        for ti, t in enumerate(types):
            iid = f"it{counter}"; counter += 1
            base = STYLE_W * style_dirs[style] + TYPE_W * type_offsets[ti]
            vec = type_transforms[ti] @ base + NOISE_W * rng.randn(dim).astype("float32")
            vec /= np.linalg.norm(vec)
            embeddings[iid] = vec.astype("float32")
            meta[iid] = ItemMeta(iid, t, f"{t} s{style}")
            ids.append(iid)
            item_by_style_type.setdefault((style, t), []).append(iid)
        outfits.append(Outfit(f"set{o}", ids))

    data = PolyvoreData(embeddings=embeddings, meta=meta, outfits=outfits, dim=dim)

    # build compatibility pairs: positives = real outfits, negatives = style-corrupted
    all_styles = list(range(n_style_clusters))
    for o, outfit in enumerate(outfits):
        data.compat_pairs.append((1, list(outfit.item_ids)))
        # corrupt: replace one item with a same-type item from a different style
        style = int(meta[outfit.item_ids[0]].title.split("s")[-1])
        corrupt = list(outfit.item_ids)
        swap_pos = rng.randint(len(corrupt))
        t = meta[corrupt[swap_pos]].category
        other_styles = [s for s in all_styles if s != style and (s, t) in item_by_style_type]
        if other_styles:
            s2 = rng.choice(other_styles)
            corrupt[swap_pos] = rng.choice(item_by_style_type[(s2, t)])
            data.compat_pairs.append((0, corrupt))

    # build FITB questions: context = outfit minus one item; candidates = correct + distractors
    for o, outfit in enumerate(outfits):
        if len(outfit.item_ids) < 3:
            continue
        blank = rng.randint(len(outfit.item_ids))
        correct = outfit.item_ids[blank]
        context = [x for i, x in enumerate(outfit.item_ids) if i != blank]
        t = meta[correct].category
        style = int(meta[correct].title.split("s")[-1])
        # distractors: same type, different style (so the task needs style, not type)
        distractors = []
        for s in all_styles:
            if s != style and (s, t) in item_by_style_type:
                distractors += item_by_style_type[(s, t)]
        rng.shuffle(distractors)
        cands = [correct] + distractors[:3]
        if len(cands) < 4:
            continue
        order = list(range(len(cands)))
        rng.shuffle(order)
        cands = [cands[i] for i in order]
        data.fitb.append(FITBQuestion(context, cands, cands.index(correct)))

    log.info("synthetic polyvore: %d items, %d outfits, %d compat pairs, %d FITB",
             len(meta), len(outfits), len(data.compat_pairs), len(data.fitb))
    return data


def split_outfits(data: PolyvoreData, val_frac: float = 0.2, seed: int = 0):
    """Split by OUTFIT (not item) to avoid leakage; returns (train_idx, val_idx)."""
    rng = np.random.RandomState(seed)
    idx = np.arange(len(data.outfits))
    rng.shuffle(idx)
    cut = int(len(idx) * (1 - val_frac))
    return idx[:cut], idx[cut:]
