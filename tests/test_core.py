"""
Tests for the Phase-1 retrieval foundation. Run with the hash backend so they
pass offline / in CI:  AURALENS_EMBED_BACKEND=hash pytest -q
"""
import os
os.environ["AURALENS_EMBED_BACKEND"] = "hash"

import numpy as np
import pytest

from auralens.core import (
    get_embedder, VectorIndex, Item,
    visual_search, similar_items, suggest_outfit, compatibility_score,
    evaluate_retrieval, recall_at_k, average_precision,
)


@pytest.fixture(scope="module")
def populated():
    emb = get_embedder()
    cats = ["top", "bottom", "shoes", "outerwear"]
    colors = {"red": (200, 40, 40), "blue": (40, 60, 200), "black": (25, 25, 25)}
    import cv2
    items, imgs = [], []
    for cat in cats:
        for cn, rgb in colors.items():
            items.append(Item(id=f"{cat}-{cn}", category=cat, title=f"{cn} {cat}"))
            imgs.append(np.full((96, 96, 3), rgb, np.uint8))
    idx = VectorIndex(dim=emb.dim)
    idx.add(emb.embed_images(imgs), items)
    return emb, idx, items


def test_embedder_contract():
    emb = get_embedder()
    v = emb.embed_text("a white shirt")
    assert v.shape == (emb.dim,)
    assert abs(np.linalg.norm(v) - 1.0) < 1e-4  # L2-normalized


def test_index_add_and_len(populated):
    _, idx, items = populated
    assert len(idx) == len(items)


def test_search_returns_k(populated):
    emb, idx, _ = populated
    import numpy as np
    hits = visual_search(idx, emb, np.full((96, 96, 3), (200, 40, 40), np.uint8), k=5)
    assert len(hits) == 5
    assert all(-1.0 <= h.score <= 1.0001 for h in hits)


def test_category_filter(populated):
    emb, idx, _ = populated
    import numpy as np
    hits = visual_search(idx, emb, np.full((96, 96, 3), (40, 60, 200), np.uint8),
                         k=4, category="shoes")
    assert all(h.item.category == "shoes" for h in hits)


def test_similar_excludes_self(populated):
    _, idx, _ = populated
    hits = similar_items(idx, "top-red", k=3)
    assert all(h.item.id != "top-red" for h in hits)


def test_similar_finds_same_color(populated):
    # querying an indexed blue item should surface other blue items strongly
    _, idx, _ = populated
    hits = similar_items(idx, "shoes-blue", k=3)
    blue = [h for h in hits if h.item.id.endswith("blue")]
    assert len(blue) >= 1


def test_outfit_has_distinct_categories(populated):
    emb, idx, _ = populated
    out = suggest_outfit(idx, emb, anchor_item_id="top-black")
    assert out is not None
    cats = [i.category for i in out.items]
    assert len(cats) == len(set(cats))  # no duplicate slots
    assert 0.0 <= out.score <= 1.0


def test_compatibility_score_range():
    a = np.random.RandomState(0).randn(8, 16).astype("float32")
    s = compatibility_score([a[0], a[1], a[2]])
    assert 0.0 <= s <= 1.0
    assert compatibility_score([a[0]]) == 0.0  # need >=2 items


def test_metrics_math():
    assert recall_at_k(["a", "b", "c"], {"b", "x"}, 3) == 0.5
    assert average_precision(["a", "b"], {"a"}) == 1.0
    assert average_precision(["x", "a"], {"a"}) == 0.5


def test_evaluate_retrieval_runs(populated):
    _, idx, items = populated
    qvecs = {it.id: idx.get_vector(it.id) for it in items}

    def relevance(qid):
        color = qid.split("-")[1]
        return {it.id for it in items if it.id.endswith(color) and it.id != qid}

    m = evaluate_retrieval(idx, qvecs, relevance, ks=(1, 5))
    assert "recall@5" in m and "mAP" in m
    assert 0.0 <= m["mAP"] <= 1.0


def test_persistence_roundtrip(populated, tmp_path):
    _, idx, _ = populated
    idx.save(str(tmp_path / "idx"))
    loaded = VectorIndex.load(str(tmp_path / "idx"))
    assert len(loaded) == len(idx)
    assert loaded.dim == idx.dim


def test_score_outfit_by_ids(populated):
    _, idx, _ = populated
    from auralens.core.styling import score_outfit_by_ids
    ids = ["top-red", "bottom-red", "shoes-red"]
    r = score_outfit_by_ids(idx, ids)
    assert 0.0 <= r["score"] <= 1.0
    assert set(r["contributions"].keys()) == set(ids)


def test_rank_slot_candidates(populated):
    _, idx, _ = populated
    from auralens.core.styling import rank_slot_candidates
    ranked = rank_slot_candidates(idx, ["bottom-blue", "shoes-blue"], "top")
    assert all(c["category"] == "top" for c in ranked)
    # ranked descending by score
    scores = [c["score"] for c in ranked]
    assert scores == sorted(scores, reverse=True)


def test_projection_shapes_and_clustering(populated):
    _, idx, _ = populated
    from auralens.core.projection import project_index, pca_2d
    import numpy as np
    # pca returns 2D coords + variance ratios that sum to <= 1
    coords, var = pca_2d(np.random.RandomState(0).randn(30, 64))
    assert coords.shape == (30, 2)
    assert 0 <= var[0] <= 1 and 0 <= var[1] <= 1
    # project_index returns one point per item, coords in [0,1]
    out = project_index(idx, model=None, space="clip")
    assert len(out["points"]) == len(idx.items)
    for p in out["points"]:
        assert 0.0 <= p["x"] <= 1.0 and 0.0 <= p["y"] <= 1.0
    assert out["space"] == "clip"
