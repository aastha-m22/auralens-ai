"""
auralens.core.index
====================
The retrieval engine: a FAISS index over item embeddings plus a parallel
metadata store. This is what turns "a pile of clothing images" into a
searchable visual database.

We use IndexFlatIP (exact inner-product search). On L2-normalized vectors,
inner product is cosine similarity, so this is exact cosine k-NN. Flat is the
right call for a portfolio-scale catalog (thousands to low millions): it's
exact, has no training step, and demonstrates that you understand what the
index actually computes rather than treating it as a black box. The code is
structured so swapping to IndexIVFFlat / HNSW later is a one-line change.

The index and metadata persist to disk so a closet survives restarts — the
persistence that gives the product its retention loop.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np

from .embeddings import l2_normalize

log = logging.getLogger("auralens.index")


@dataclass
class Item:
    id: str
    image_path: str = ""
    category: str = "unknown"      # top / bottom / shoes / outerwear / dress / accessory
    title: str = ""
    source: str = "user"           # user | catalog
    extra: Dict = field(default_factory=dict)


@dataclass
class SearchHit:
    item: Item
    score: float                   # cosine similarity in [-1, 1]


class VectorIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.items: List[Item] = []
        self._id_to_pos: Dict[str, int] = {}

    # ---- mutation ----
    def add(self, embeddings: np.ndarray, items: List[Item]) -> None:
        embeddings = l2_normalize(np.asarray(embeddings, dtype="float32"))
        if embeddings.ndim == 1:
            embeddings = embeddings[None, :]
        if embeddings.shape[0] != len(items):
            raise ValueError("embeddings and items count mismatch")
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {embeddings.shape[1]}")
        start = len(self.items)
        self.index.add(embeddings)
        for offset, it in enumerate(items):
            self._id_to_pos[it.id] = start + offset
            self.items.append(it)
        log.info("indexed %d items (total=%d)", len(items), len(self.items))

    # ---- query ----
    def search(self, query_vec: np.ndarray, k: int = 10,
               category: Optional[str] = None,
               exclude_ids: Optional[set] = None) -> List[SearchHit]:
        if len(self.items) == 0:
            return []
        q = l2_normalize(np.asarray(query_vec, dtype="float32"))[None, :]
        # over-fetch when filtering so we still return k after removing excluded/cat-mismatch
        fetch = k if (category is None and not exclude_ids) else min(len(self.items), k * 8)
        scores, idxs = self.index.search(q, fetch)
        hits: List[SearchHit] = []
        exclude_ids = exclude_ids or set()
        for score, pos in zip(scores[0], idxs[0]):
            if pos == -1:
                continue
            item = self.items[pos]
            if item.id in exclude_ids:
                continue
            if category and item.category != category:
                continue
            hits.append(SearchHit(item=item, score=float(score)))
            if len(hits) >= k:
                break
        return hits

    def get_vector(self, item_id: str) -> Optional[np.ndarray]:
        pos = self._id_to_pos.get(item_id)
        if pos is None:
            return None
        return self.index.reconstruct(pos)

    def __len__(self) -> int:
        return len(self.items)

    # ---- persistence ----
    def save(self, directory: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        with open(d / "items.json", "w") as f:
            json.dump([asdict(it) for it in self.items], f, indent=2)
        log.info("saved index (%d items) to %s", len(self.items), directory)

    @classmethod
    def load(cls, directory: str) -> "VectorIndex":
        d = Path(directory)
        index = faiss.read_index(str(d / "index.faiss"))
        obj = cls(dim=index.d)
        obj.index = index
        with open(d / "items.json") as f:
            raw = json.load(f)
        obj.items = [Item(**r) for r in raw]
        obj._id_to_pos = {it.id: i for i, it in enumerate(obj.items)}
        log.info("loaded index (%d items) from %s", len(obj.items), directory)
        return obj
