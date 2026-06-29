"""
auralens.core.embeddings
=========================
The representation layer. This is the spine of the whole system: every item and
every text query becomes a vector in one shared space, and all downstream
features (search, ranking, clustering, and later the compatibility model) are
operations on those vectors.

Design choice that matters:
    The embedding model is behind an interface (`Embedder`) with two backends.

    1. ClipEmbedder  — real CLIP / SigLIP via open_clip. This is what runs in
       production and what the ML story rests on. It produces a genuine joint
       image-text embedding space.

    2. HashEmbedder  — a deterministic, dependency-light fallback that maps the
       SAME inputs to vectors with the SAME interface and dimensionality. It is
       NOT machine learning and never pretends to be; its only job is to let the
       full retrieval/ranking/API/eval pipeline be exercised and tested in
       environments where large model weights can't be fetched (CI, this
       sandbox, an offline laptop).

    The backend is selected by AURALENS_EMBED_BACKEND ("clip" | "hash").
    Default is "clip"; tests and offline runs set "hash".

Because both backends satisfy the identical `Embedder` contract, the system is
provably correct end-to-end with the hash backend, then runs unchanged on real
CLIP by flipping one environment variable.
"""
from __future__ import annotations

import hashlib
import logging
import os
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import List, Sequence

import numpy as np

log = logging.getLogger("auralens.embeddings")

# open_clip pretrained tags. ViT-B-32 is a good speed/quality default for a
# portfolio project; swap to a SigLIP checkpoint here without touching anything
# else in the codebase.
CLIP_ARCH = os.getenv("AURALENS_CLIP_ARCH", "ViT-B-32")
CLIP_PRETRAINED = os.getenv("AURALENS_CLIP_PRETRAINED", "laion2b_s34b_b79k")
CLIP_DIM = 512  # ViT-B-32 output dim


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float32")
    if v.ndim == 1:
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


class Embedder(ABC):
    """Contract every backend must satisfy. Vectors are L2-normalized so that
    inner product == cosine similarity (what FAISS IndexFlatIP expects)."""

    dim: int
    name: str

    @abstractmethod
    def embed_images(self, images: Sequence["object"]) -> np.ndarray: ...

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_image(self, image) -> np.ndarray:
        return self.embed_images([image])[0]

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]


# --------------------------------------------------------------------------- #
#  Real backend — CLIP / SigLIP
# --------------------------------------------------------------------------- #
class ClipEmbedder(Embedder):
    name = "clip"

    def __init__(self) -> None:
        import torch  # imported lazily so the hash backend needs no torch
        import open_clip

        self._torch = torch
        log.info("loading CLIP %s / %s ...", CLIP_ARCH, CLIP_PRETRAINED)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_ARCH, pretrained=CLIP_PRETRAINED
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(CLIP_ARCH)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.dim = self.model.visual.output_dim
        log.info("CLIP ready on %s (dim=%d)", self.device, self.dim)

    def embed_images(self, images) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        batch = []
        for im in images:
            if not isinstance(im, Image.Image):
                im = Image.fromarray(np.asarray(im))
            batch.append(self.preprocess(im.convert("RGB")))
        x = torch.stack(batch).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(x)
        return l2_normalize(feats.cpu().numpy())

    def embed_texts(self, texts) -> np.ndarray:
        torch = self._torch
        tokens = self.tokenizer(list(texts)).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
        return l2_normalize(feats.cpu().numpy())


# --------------------------------------------------------------------------- #
#  Fallback backend — deterministic, NOT ML (clearly labeled)
# --------------------------------------------------------------------------- #
class HashEmbedder(Embedder):
    """Maps inputs to fixed vectors via hashed visual/text statistics. It exists
    ONLY to exercise the pipeline offline. It captures coarse colour structure
    for images (so visually different items get different vectors and retrieval
    is demonstrably non-trivial), but it has no learned semantics. Never present
    this as the model."""

    name = "hash"

    def __init__(self, dim: int = CLIP_DIM) -> None:
        self.dim = dim

    def _vec_from_seed(self, seed: bytes) -> np.ndarray:
        # expand a hash into `dim` floats deterministically
        out = np.empty(self.dim, dtype="float32")
        i = 0
        counter = 0
        while i < self.dim:
            h = hashlib.sha256(seed + counter.to_bytes(4, "little")).digest()
            chunk = np.frombuffer(h, dtype=np.uint8).astype("float32") / 255.0 - 0.5
            take = min(len(chunk), self.dim - i)
            out[i:i + take] = chunk[:take]
            i += take
            counter += 1
        return out

    def embed_images(self, images) -> np.ndarray:
        import cv2

        vecs = []
        for im in images:
            arr = np.asarray(im)
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
            if arr.shape[2] == 4:
                arr = arr[:, :, :3]
            small = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
            # coarse colour signature -> seed, so similar-looking images land near each other
            sig = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()
            sig = (sig / (sig.sum() + 1e-6) * 255).astype(np.uint8).tobytes()
            base = self._vec_from_seed(b"img" + sig)
            # blend the colour histogram into the first bins for real signal
            hist = np.resize(np.frombuffer(sig, dtype=np.uint8).astype("float32") / 255.0, self.dim)
            vecs.append(base * 0.3 + (hist - hist.mean()))
        return l2_normalize(np.array(vecs, dtype="float32"))

    def embed_texts(self, texts) -> np.ndarray:
        vecs = []
        for t in texts:
            seed = b"txt" + hashlib.sha256(t.lower().strip().encode()).digest()
            vecs.append(self._vec_from_seed(seed))
        return l2_normalize(np.array(vecs, dtype="float32"))


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    backend = os.getenv("AURALENS_EMBED_BACKEND", "clip").lower()
    if backend == "hash":
        log.warning("using HASH embedder (offline fallback, NOT machine learning)")
        return HashEmbedder()
    try:
        return ClipEmbedder()
    except Exception as e:
        log.error("CLIP backend unavailable (%s). Set AURALENS_EMBED_BACKEND=hash "
                  "to run offline, or check your internet / weights cache.", e)
        raise
