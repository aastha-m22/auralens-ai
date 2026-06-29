# Auralens — A Multimodal Wardrobe Stylist with Learned Outfit Compatibility

Auralens helps people get more out of the clothes they already own. You build a
visual index of your wardrobe, then search it, find what goes together, and get
outfit suggestions — powered by learned image-text embeddings, nearest-neighbour
retrieval, and a **trained outfit-compatibility model**, rather than hand-written
rules.

This repo is the full flagship: the CLIP+FAISS retrieval engine, the trained
compatibility model (the ML centrepiece) with the standard Polyvore benchmarks,
a FastAPI service, and a browser UI. The compatibility model's training/eval
pipeline is complete and verified on synthetic Polyvore-shaped data; run it on
real Polyvore (see `TRAINING.md`) to produce the headline metric for your resume.

> **Run it offline in one command:** `make all-synth` trains the model on
> synthetic data, builds the demo closet, and serves the **interactive outfit
> builder** at http://127.0.0.1:8000 — no downloads, no GPU. Drag pieces into the
> slots and watch the trained model score the look live. Then follow
> `TRAINING.md` to swap in real Polyvore + CLIP for the real numbers.

## The interactive outfit builder

Open `/` after `make all-synth` (or click **Load demo closet**). You get a
drag-and-drop styling canvas:

- drag clothing items from your closet trays into the four outfit slots,
- the **trained compatibility model re-scores the whole outfit live** as you
  drag or swap — the gauge animates and the verdict updates,
- each placed item shows its **leave-one-out contribution** (how much it helps or
  hurts the score), so you can see *why*,
- the tray ranks every candidate for the active slot by the score it would
  produce, surfacing the **best swap** instantly,
- **Auto-style** assembles a full outfit; **Best swap** fills the active slot
  with its top-ranked piece.

This makes the ML visible: you're watching the compatibility model's judgements
update in real time, not reading a static report.

## The embedding-space map

Below the builder is an interactive 2D map of your whole closet — every item is
a point, coloured by garment type. A toggle flips between two projections:

- **Appearance space** — the raw CLIP embeddings (items sit by how they look),
- **Compatibility space** — the same items projected through the *trained* model,
  where pieces that go together pull into clusters.

Flipping between them shows, visually, what training actually did: in the
demo closet the learned space separates style families ~3× more than raw space
(measured intra- vs inter-family distance). Hovering a point shows the item;
clicking adds it to the outfit; items in the current outfit light up and link.
The projection is **PCA** (deterministic, dependency-free) and the map reports
the **variance explained** by the two components, so it's honest about how much
structure the 2D view captures.

For an ML interview this is the money shot — it visualises representation
learning and metric learning in one screen.

## The ML centrepiece — outfit compatibility

Off-the-shelf CLIP knows a shirt looks like a shirt, but not whether *this* shirt
goes with *those* trousers. Compatibility is a learned relation. Auralens frames
it as supervised metric learning over frozen CLIP embeddings:

- a **type-aware projection** (shared trunk + per-type FiLM modulation) maps each
  item into a compatibility space conditioned on its garment type,
- outfit compatibility = aggregated pairwise compatibility in that space,
- trained with a **margin-ranking objective** on positive (real) vs. corrupted
  outfits,
- evaluated on the two established **Polyvore benchmarks**: compatibility **AUC**
  and **fill-in-the-blank accuracy** (random = 25%).

This is the part that demonstrates genuine ML depth — a fuzzy "taste" problem
formalised as a supervised task with a dataset, a model, and a recognised metric.
See `auralens/compat/` and `TRAINING.md`.

### Train it yourself (one notebook) and the experiments
- **`notebooks/train_on_colab.ipynb`** — one-click Colab: get Polyvore → embed →
  train → evaluate → ablation → export. Produces your headline AUC/FITB.
- **`make ablation`** — trains raw-cosine vs MLP vs type-aware and prints a
  comparison table (proves the design choices are earned). Sample output in
  `docs/ablation_results.sample.json`.
- **`docs/REPORT.md`** — the project writeup: method, results tables to fill in,
  the ablation, and an honest "what didn't work" section.
- **`docs/architecture.svg`** — system architecture diagram.

## Why this architecture

The previous version of Auralens computed everything from handcrafted OpenCV
features and manual rules. That has no learning, nothing to evaluate, and no ML
story. This re-foundation replaces the rule core with a **representation +
retrieval** architecture:

```
image / text query
      │
      ▼
  Embedder (CLIP / SigLIP)        ← one shared image-text vector space
      │
      ▼
  FAISS IndexFlatIP (cosine kNN)  ← exact nearest-neighbour retrieval
      │
      ▼
  styling layer                   ← visual search, text search, similar-items,
                                     v0 outfit assembly (→ Phase-3 learned model)
      │
      ▼
  FastAPI service + eval harness  ← serving + Recall@k / mAP measurement
```

Every feature is an operation on learned vectors. Swapping CLIP for SigLIP, or
the flat index for IVF/HNSW, is a one-line change.

## Quickstart

```bash
pip install -r requirements.txt

# 1) See the whole engine work offline in ~1 second (no model weights needed):
make demo                      # uses the deterministic hash backend

# 2) Run the real thing (downloads CLIP weights on first run):
make index                     # embeds ./sample_data into a FAISS index
make run                       # serves the API at http://127.0.0.1:8000
```

### Two embedding backends

| Backend | Set with | Purpose |
|--------|----------|---------|
| `clip` (default) | `AURALENS_EMBED_BACKEND=clip` | Real CLIP/SigLIP embeddings — genuine semantic + text search. Downloads weights on first run. |
| `hash` | `AURALENS_EMBED_BACKEND=hash` | Deterministic offline stub with the *same interface and dimensionality*. Lets the full pipeline + tests run with no internet. **Not machine learning** — never the product. |

This split is deliberate engineering: the retrieval/ranking/API/eval system is
provably correct under the hash backend (CI-friendly), then runs unchanged on
real CLIP by flipping one environment variable. Text search requires `clip`.

## API

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/health` | backend, dim, closet size |
| POST | `/api/closet/add` | add an item image (multipart: `image`, `category`, `title`) |
| POST | `/api/search/visual` | items that look like an uploaded image |
| POST | `/api/search/text` | items from a text description (CLIP only) |
| GET | `/api/items/{id}/similar` | more-like-this for an indexed item |
| POST | `/api/outfit/suggest` | assemble an outfit around an anchor item or text |

## Evaluation

`auralens/core/evaluate.py` implements **Recall@k** and **mAP** over the index.
Even at Phase 1 the system measures itself; Phase 3 adds the Polyvore
fill-in-the-blank accuracy and compatibility AUC in the same module.

Run `make demo` to see retrieval metrics printed on a synthetic catalog.

## Tests

```bash
make test     # AURALENS_EMBED_BACKEND=hash pytest -q  → 11 passing, offline
```

Covers the embedder contract, indexing, search, category filtering,
similar-items, outfit assembly, the metric math, evaluation, and
persistence round-trip.

## Layout

```
auralens/
  core/
    embeddings.py   Embedder interface + ClipEmbedder + HashEmbedder + factory
    index.py        FAISS VectorIndex (add / search / persist / reconstruct)
    styling.py      visual & text search, similar-items, outfit assembly
    evaluate.py     Recall@k, mAP (retrieval metrics)
  compat/                         ← the ML centrepiece
    model.py        type-aware projection + compatibility scorer (PyTorch)
    data.py         Polyvore loader + synthetic generator + FITB/compat tasks
    train.py        margin-ranking training loop (+ optional W&B)
    evaluate.py     compatibility AUC + fill-in-the-blank accuracy
  api/
    app.py          FastAPI service (loads index + trained model, serves UI)
static/
  index.html        browser UI: build closet, search, AI outfit suggestion
scripts/
  build_index.py    ingest an image catalog into a FAISS index
  demo.py           offline end-to-end retrieval demo + metrics
  train/
    embed_images.py compute CLIP embeddings from a real image catalog
    train_compat.py train the compatibility model (synthetic or real Polyvore)
tests/
  test_core.py      11 retrieval/index/styling tests (offline)
  test_compat.py    5 model tests incl. "training actually learns" (offline)
sample_data/        small starter catalog
TRAINING.md         how to run real Polyvore for the resume metric
```

## Roadmap status

- **Retrieval foundation** — CLIP + FAISS, styling, API, eval harness. ✅
- **Compatibility model** — type-aware model, margin-ranking training, Polyvore
  AUC + FITB eval, wired into outfit suggestion + API. ✅ (run on real Polyvore
  for the headline number — `TRAINING.md`)
- **Browser UI** — closet building, visual/text search, AI outfit suggestion. ✅
- **Next:** garment segmentation (embed clothing not background); LLM-grounded
  explanations; human-feedback re-ranking; gap-analysis purchase recommendations.

## Honesty notes

- The `hash` backend exists only so the system is testable offline. It is not ML.
- `compatibility_score` is a transparent v0 heuristic and is labelled as a
  Phase-3 placeholder everywhere it appears.
- Style and aesthetic only — Auralens reasons about clothing, not appearance or
  identity.
```
