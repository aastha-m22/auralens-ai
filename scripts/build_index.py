"""
scripts/build_index.py
======================
Ingest a catalog of clothing images into a persistent FAISS index.

Usage:
    python scripts/build_index.py --images ./sample_data --out ./data/index

Directory convention: images live in per-category subfolders, e.g.
    sample_data/top/shirt1.jpg
    sample_data/bottom/jeans1.jpg
The subfolder name becomes the item category. Files in the root are tagged
'unknown'. Embeddings are computed in batches and cached in the index.

Set AURALENS_EMBED_BACKEND=hash to build an index offline (pipeline test),
or leave default 'clip' for real embeddings.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from PIL import Image

from auralens.core import get_embedder, VectorIndex, Item

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("build_index")

VALID = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def gather(images_dir: Path):
    items, paths = [], []
    for p in sorted(images_dir.rglob("*")):
        if p.suffix.lower() not in VALID:
            continue
        category = p.parent.name if p.parent != images_dir else "unknown"
        items.append(Item(id=f"{category}-{p.stem}", image_path=str(p),
                          category=category, title=p.stem.replace("_", " "), source="catalog"))
        paths.append(p)
    return items, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="./data/index")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    emb = get_embedder()
    index = VectorIndex(dim=emb.dim)
    items, paths = gather(Path(args.images))
    if not items:
        log.error("no images found under %s", args.images)
        return
    log.info("embedding %d images with %s backend...", len(items), emb.name)

    for i in range(0, len(items), args.batch):
        batch_items = items[i:i + args.batch]
        batch_imgs = [Image.open(p).convert("RGB") for p in paths[i:i + args.batch]]
        vecs = emb.embed_images(batch_imgs)
        index.add(vecs, batch_items)
        log.info("  %d/%d", min(i + args.batch, len(items)), len(items))

    index.save(args.out)
    log.info("done: %d items -> %s", len(index), args.out)


if __name__ == "__main__":
    main()
