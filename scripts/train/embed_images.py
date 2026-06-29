"""
scripts/train/embed_images.py
=============================
Compute CLIP embeddings for a directory of item images and save them as a
{item_id: vector} .npy — the format the compatibility trainer and the FAISS
index both consume. This is the bridge from raw images to the ML pipeline.

For real Polyvore:
    python scripts/train/embed_images.py \
        --images /path/to/polyvore/images \
        --out /path/to/clip_embeddings.npy

item_id is the image filename stem (Polyvore names images <item_id>.jpg), so the
output keys line up with the metadata/outfit files automatically.

Requires the CLIP backend (downloads weights on first run). Batched for speed.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from auralens.core.embeddings import get_embedder

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("embed_images")

VALID = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="./data/clip_embeddings.npy")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    emb = get_embedder()
    if emb.name != "clip":
        log.warning("backend is '%s', not 'clip' — embeddings will not be semantic. "
                    "Set AURALENS_EMBED_BACKEND=clip for real features.", emb.name)

    paths = [p for p in sorted(Path(args.images).rglob("*")) if p.suffix.lower() in VALID]
    if not paths:
        log.error("no images under %s", args.images)
        return
    log.info("embedding %d images...", len(paths))

    out = {}
    for i in range(0, len(paths), args.batch):
        chunk = paths[i:i + args.batch]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        vecs = emb.embed_images(imgs)
        for p, v in zip(chunk, vecs):
            out[p.stem] = v.astype("float32")
        log.info("  %d/%d", min(i + args.batch, len(paths)), len(paths))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, out, allow_pickle=True)
    log.info("saved %d embeddings -> %s", len(out), args.out)


if __name__ == "__main__":
    main()
