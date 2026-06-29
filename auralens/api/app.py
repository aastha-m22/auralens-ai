"""
auralens.api.app
================
FastAPI service exposing the retrieval-based styling engine.

Endpoints
  GET  /api/health
  POST /api/closet/add          add an item image to the closet index
  POST /api/search/visual       find items that look like an uploaded image
  POST /api/search/text         find items from a text description (CLIP only)
  GET  /api/items/{id}/similar  more-like-this for an indexed item
  POST /api/outfit/suggest      assemble an outfit around an anchor item or text

Models/embedder load once at startup (singleton). The index persists to disk so
a closet survives restarts.
"""
from __future__ import annotations

import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from auralens.core import (
    get_embedder, VectorIndex, Item,
    visual_search, text_search, similar_items, suggest_outfit,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s")
log = logging.getLogger("auralens.api")

INDEX_DIR = os.getenv("AURALENS_INDEX_DIR", "./data/index")
MODEL_PATH = os.getenv("AURALENS_COMPAT_MODEL", "./data/compat_model.pt")
STATIC_DIR = Path(__file__).parent.parent.parent / "static"
MAX_BYTES = 12 * 1024 * 1024

app = FastAPI(title="Auralens", version="0.2.0",
              description="Multimodal wardrobe stylist — CLIP embeddings + FAISS retrieval "
                          "+ a trained outfit-compatibility model.")

_state = {"embedder": None, "index": None, "compat_model": None}


def _err(status, code, msg, rid):
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": msg}, "request_id": rid},
                        headers={"X-Request-ID": rid})


@app.middleware("http")
async def trace(request: Request, call_next):
    rid = uuid.uuid4().hex[:8]
    request.state.rid = rid
    try:
        resp = await call_next(request)
    except Exception:
        log.exception("[%s] unhandled", rid)
        return _err(500, "internal_error", "Something went wrong.", rid)
    resp.headers["X-Request-ID"] = rid
    return resp


@app.on_event("startup")
def _startup():
    log.info("loading embedder (backend=%s)...", os.getenv("AURALENS_EMBED_BACKEND", "clip"))
    emb = get_embedder()
    _state["embedder"] = emb
    if (Path(INDEX_DIR) / "index.faiss").exists():
        _state["index"] = VectorIndex.load(INDEX_DIR)
    else:
        _state["index"] = VectorIndex(dim=emb.dim)
    # load trained compatibility model if present (Phase 3); else v0 heuristic
    if Path(MODEL_PATH).exists():
        try:
            from auralens.compat import load_model
            _state["compat_model"] = load_model(MODEL_PATH)
            log.info("loaded trained compatibility model from %s", MODEL_PATH)
        except Exception as e:
            log.warning("could not load compat model (%s); using v0 heuristic", e)
    log.info("ready: backend=%s dim=%d items=%d compat=%s", emb.name, emb.dim,
             len(_state["index"]), "trained" if _state["compat_model"] else "v0")


def _read_image(file: UploadFile) -> Image.Image:
    data = file.file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image too large (max 12MB)")
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(422, "could not decode image")


def _hit_json(h):
    return {"id": h.item.id, "category": h.item.category, "title": h.item.title,
            "source": h.item.source, "score": round(h.score, 4)}


@app.get("/api/health")
def health():
    emb = _state["embedder"]
    return {"status": "ok", "backend": emb.name if emb else None,
            "dim": emb.dim if emb else None, "items": len(_state["index"]) if _state["index"] else 0,
            "compat_engine": "trained" if _state["compat_model"] else "v0_heuristic",
            "version": app.version}


@app.post("/api/closet/add")
def closet_add(request: Request, image: UploadFile = File(...),
               category: str = Form("unknown"), title: str = Form("")):
    emb, index = _state["embedder"], _state["index"]
    img = _read_image(image)
    item_id = f"{category}-{uuid.uuid4().hex[:8]}"
    vec = emb.embed_image(img)
    item = Item(id=item_id, category=category, title=title or category, source="user")
    index.add(vec, [item])
    index.save(INDEX_DIR)
    return {"added": item_id, "category": category, "closet_size": len(index),
            "request_id": request.state.rid}


@app.post("/api/search/visual")
def search_visual(request: Request, image: UploadFile = File(...),
                  k: int = Form(10), category: Optional[str] = Form(None)):
    emb, index = _state["embedder"], _state["index"]
    if len(index) == 0:
        raise HTTPException(400, "index is empty — add items or load a catalog first")
    img = _read_image(image)
    hits = visual_search(index, emb, img, k=k, category=category)
    return {"results": [_hit_json(h) for h in hits], "request_id": request.state.rid}


@app.post("/api/search/text")
def search_text(request: Request, query: str = Form(...),
                k: int = Form(10), category: Optional[str] = Form(None)):
    emb, index = _state["embedder"], _state["index"]
    if emb.name != "clip":
        raise HTTPException(409, "text search needs the CLIP backend "
                                 "(set AURALENS_EMBED_BACKEND=clip)")
    if len(index) == 0:
        raise HTTPException(400, "index is empty")
    hits = text_search(index, emb, query, k=k, category=category)
    return {"query": query, "results": [_hit_json(h) for h in hits],
            "request_id": request.state.rid}


@app.get("/api/items/{item_id}/similar")
def items_similar(request: Request, item_id: str, k: int = 8):
    index = _state["index"]
    hits = similar_items(index, item_id, k=k)
    if not hits and item_id not in {it.id for it in index.items}:
        raise HTTPException(404, f"item '{item_id}' not found")
    return {"item_id": item_id, "results": [_hit_json(h) for h in hits],
            "request_id": request.state.rid}


@app.post("/api/outfit/suggest")
def outfit_suggest(request: Request, anchor_item_id: Optional[str] = Form(None),
                   prefer_text: Optional[str] = Form(None)):
    emb, index = _state["embedder"], _state["index"]
    if len(index) == 0:
        raise HTTPException(400, "index is empty")
    out = suggest_outfit(index, emb, anchor_item_id=anchor_item_id,
                         prefer_text=prefer_text, model=_state["compat_model"])
    if out is None:
        raise HTTPException(422, "could not assemble an outfit from the current index")
    return {"outfit": [_hit_json_item(i) for i in out.items], "score": out.score,
            "rationale": out.rationale,
            "compat_engine": "trained" if _state["compat_model"] else "v0_heuristic",
            "request_id": request.state.rid}


@app.get("/api/embedding/map")
def embedding_map(request: Request, space: str = "compat"):
    """2D projection of all closet items for the embedding-space map. `space` is
    'compat' (through the trained model — where compatible items cluster) or
    'clip' (raw appearance space). Shows how training reorganises the wardrobe."""
    from auralens.core.projection import project_index
    result = project_index(_state["index"], model=_state["compat_model"], space=space)
    result["has_trained_model"] = _state["compat_model"] is not None
    result["request_id"] = request.state.rid
    return result


@app.post("/api/demo/seed")
def demo_seed(request: Request):
    """Generate the built-in demo closet and index it, so the interactive UI
    works with zero setup (for a recruiter opening it cold)."""
    import subprocess, sys
    from pathlib import Path
    emb = _state["embedder"]
    # build directly in-process (no subprocess) using the same generator
    import numpy as np
    import cv2
    families = {
        "monochrome":  {"top": (235, 235, 235), "bottom": (30, 30, 30), "shoes": (20, 20, 20), "outerwear": (60, 60, 60)},
        "earthy":      {"top": (205, 180, 140), "bottom": (95, 70, 45), "shoes": (70, 50, 35), "outerwear": (120, 95, 60)},
        "navy_crisp":  {"top": (240, 240, 245), "bottom": (35, 45, 80), "shoes": (25, 30, 55), "outerwear": (45, 55, 95)},
        "warm_sunset": {"top": (230, 150, 90), "bottom": (140, 60, 50), "shoes": (90, 40, 35), "outerwear": (200, 110, 70)},
        "cool_mint":   {"top": (200, 230, 220), "bottom": (60, 110, 100), "shoes": (40, 70, 65), "outerwear": (110, 160, 150)},
    }
    slots = ["top", "bottom", "shoes", "outerwear"]
    closet_dir = STATIC_DIR / "closet"
    closet_dir.mkdir(parents=True, exist_ok=True)

    def render(rgb, slot, label):
        img = np.full((160, 160, 3), rgb[::-1], np.uint8)
        c = tuple(int(x * 0.78) for x in rgb[::-1])
        if slot == "top": cv2.rectangle(img, (45, 40), (115, 110), c, -1)
        elif slot == "bottom": cv2.rectangle(img, (55, 50), (105, 130), c, -1)
        elif slot == "shoes": cv2.ellipse(img, (80, 110), (45, 22), 0, 0, 360, c, -1)
        else:
            cv2.rectangle(img, (38, 38), (122, 120), c, -1)
            cv2.rectangle(img, (74, 38), (86, 120), rgb[::-1], -1)
        cv2.putText(img, label, (8, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    fresh = VectorIndex(dim=emb.dim)
    items, imgs = [], []
    for fam, palette in families.items():
        for slot in slots:
            rgb = palette[slot]
            img = render(rgb, slot, f"{fam[:4]}-{slot[:3]}")
            iid = f"{slot}-{fam}"
            cv2.imwrite(str(closet_dir / f"{iid}.png"), img)
            items.append(Item(id=iid, image_path=f"/static/closet/{iid}.png",
                              category=slot, title=f"{fam.replace('_', ' ')} {slot}", source="catalog"))
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    fresh.add(emb.embed_images(imgs), items)
    fresh.save(INDEX_DIR)
    _state["index"] = fresh
    return {"seeded": len(items), "request_id": request.state.rid}


def _hit_json_item(it: Item):
    return {"id": it.id, "category": it.category, "title": it.title,
            "source": it.source, "image_path": getattr(it, "image_path", "")}


@app.get("/api/closet/items")
def closet_items(request: Request):
    """All indexed items grouped by slot — populates the draggable trays."""
    index = _state["index"]
    grouped: dict = {}
    for it in index.items:
        grouped.setdefault(it.category, []).append(_hit_json_item(it))
    return {"slots": grouped, "total": len(index), "request_id": request.state.rid}


@app.post("/api/outfit/score")
async def outfit_score(request: Request):
    """Live-score an explicit outfit (list of item ids). Returns the trained
    compatibility score plus each item's leave-one-out contribution."""
    from auralens.core.styling import score_outfit_by_ids
    body = await request.json()
    ids = body.get("item_ids", [])
    if not isinstance(ids, list):
        raise HTTPException(422, "item_ids must be a list")
    result = score_outfit_by_ids(_state["index"], ids, model=_state["compat_model"])
    result["compat_engine"] = "trained" if _state["compat_model"] else "v0_heuristic"
    result["request_id"] = request.state.rid
    return result


@app.post("/api/outfit/candidates")
async def outfit_candidates(request: Request):
    """Rank every candidate for a slot by the outfit score it would yield, given
    the currently-fixed items. Powers instant 'best swap' previews."""
    from auralens.core.styling import rank_slot_candidates
    body = await request.json()
    fixed = body.get("fixed_ids", [])
    slot = body.get("slot")
    if not slot:
        raise HTTPException(422, "slot is required")
    ranked = rank_slot_candidates(_state["index"], fixed, slot,
                                  model=_state["compat_model"], k=body.get("k", 24))
    return {"slot": slot, "candidates": ranked,
            "compat_engine": "trained" if _state["compat_model"] else "v0_heuristic",
            "request_id": request.state.rid}


# ---- serve the demo UI ----
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index_page():
    html = STATIC_DIR / "index.html"
    if html.exists():
        return HTMLResponse(html.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Auralens API</h1><p>UI not found; API is at /api/*</p>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")), log_level="warning")
