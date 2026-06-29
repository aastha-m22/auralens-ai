"""
auralens.core.evaluate
=======================
Offline evaluation for the retrieval engine. Even in Phase 1, a project that
*measures* itself reads as real ML engineering; a project that just returns
results reads as a demo.

We implement the two standard retrieval metrics:

  - Recall@k : of the items that SHOULD be retrieved for a query, what fraction
               appear in the top-k? Averaged over queries.
  - mAP      : mean Average Precision — rewards putting relevant items high in
               the ranking, not just somewhere in top-k.

Phase 3 adds the compatibility benchmark (Polyvore fill-in-the-blank accuracy
and compatibility AUC); this module is the home those metrics will live in.

Relevance here is defined by a ground-truth function the caller supplies
(e.g. "same category", or labeled match sets), so the harness is reusable for
real labeled data later.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, List

import numpy as np

from .index import VectorIndex

log = logging.getLogger("auralens.evaluate")


def average_precision(retrieved_ids: List[str], relevant_ids: set) -> float:
    if not relevant_ids:
        return 0.0
    hits, score = 0, 0.0
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            hits += 1
            score += hits / i
    return score / min(len(relevant_ids), len(retrieved_ids)) if hits else 0.0


def recall_at_k(retrieved_ids: List[str], relevant_ids: set, k: int) -> float:
    if not relevant_ids:
        return 0.0
    topk = set(retrieved_ids[:k])
    return len(topk & relevant_ids) / len(relevant_ids)


def evaluate_retrieval(
    index: VectorIndex,
    query_vectors: Dict[str, np.ndarray],
    relevance_fn: Callable[[str], set],
    ks: List[int] = (1, 5, 10),
    exclude_self: bool = True,
) -> Dict[str, float]:
    """
    query_vectors : {query_id -> embedding}
    relevance_fn  : query_id -> set of item_ids that count as correct
    Returns averaged Recall@k for each k plus mAP.
    """
    if len(index) == 0 or not query_vectors:
        return {}
    max_k = max(ks)
    recalls = {k: [] for k in ks}
    aps = []
    for qid, qvec in query_vectors.items():
        relevant = relevance_fn(qid)
        if not relevant:
            continue
        exclude = {qid} if exclude_self else None
        hits = index.search(qvec, k=max_k, exclude_ids=exclude)
        retrieved = [h.item.id for h in hits]
        for k in ks:
            recalls[k].append(recall_at_k(retrieved, relevant, k))
        aps.append(average_precision(retrieved, relevant))

    out = {f"recall@{k}": round(float(np.mean(v)), 4) for k, v in recalls.items() if v}
    out["mAP"] = round(float(np.mean(aps)), 4) if aps else 0.0
    out["n_queries"] = len(aps)
    return out
