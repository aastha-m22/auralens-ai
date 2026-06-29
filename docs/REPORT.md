# Auralens — Learning Outfit Compatibility from Visual Embeddings

*A multimodal wardrobe stylist whose core is a trained outfit-compatibility model.*

![architecture](architecture.svg)

## 1. Problem

People own plenty of clothes but stall on *what goes with what*. Off-the-shelf
vision-language models (CLIP/SigLIP) capture how a garment **looks**, but not
whether two garments **work together** — compatibility is a learned *relation*,
not visual similarity. Auralens learns that relation and uses it to retrieve,
rank, and assemble outfits from a user's own wardrobe.

This is a useful product framing (wardrobe styling has a real, monetised market)
and a clean ML problem (an established benchmark exists), which is why it's the
core of the project rather than a one-shot "rate my outfit" gimmick.

## 2. Approach

**Representation.** Each item is encoded once with a frozen CLIP image encoder.
Working on cached embeddings (not raw pixels) decouples training from the encoder
and makes experiments fast.

**Compatibility model.** A **type-aware projection** maps each frozen embedding
into a compatibility space, conditioned on the garment's type via FiLM
modulation (a shared trunk plus per-type scale/shift). Rationale: what makes a
*top* compatible differs from what makes *shoes* compatible, so the projection
should be type-conditioned — the type-aware-embedding idea from Vasileva et al.
(2018). An outfit's compatibility is the aggregated pairwise compatibility of its
items in that space.

**Objective.** Margin-ranking / contrastive: for each (real outfit, corrupted
outfit) pair — corrupted by swapping one item for a same-type item from another
outfit — the real outfit's score must exceed the corrupted one by a margin. The
model learns the *relation* and generalises to unseen items.

**Serving.** Item embeddings are indexed in FAISS (exact cosine kNN). Outfit
suggestion retrieves per-slot candidates and greedily maximises the learned
compatibility score; an interactive UI scores looks live and visualises the
embedding space (raw vs. learned).

## 3. Evaluation

Two established Polyvore benchmarks:
- **Compatibility AUC** — rank real outfits above corrupted ones (ROC-AUC).
- **Fill-in-the-blank (FITB) accuracy** — given an incomplete outfit and 4
  candidates, pick the true item (random = 25%).

Reported on the held-out **test** split.

### Headline results (fill in from your run — `notebooks/train_on_colab.ipynb`)

| Split | Compatibility AUC | FITB accuracy |
|---|--:|--:|
| Validation | _ | _ |
| **Test** | **_** | **_** |

*Published baselines land around 0.85–0.90 AUC and ~55–60% FITB; report exactly
what you measure.*

### Ablation — do the design choices earn their place?

Identical training for three variants (`scripts/train/run_ablation.py`):

| Model | Params | Compat AUC | FITB | Notes |
|---|--:|--:|--:|---|
| Raw CLIP cosine (no training) | ~0 | _ | _ | does training help at all? |
| MLP projection (no type-awareness) | ~165k | _ | _ | value of learning a projection |
| **Type-aware (ours)** | ~169k | **_** | **_** | value of type conditioning |

The type-aware model adds only ~4k params over the plain MLP, so any gain is
attributable to **type conditioning**, not extra capacity. On the synthetic
sanity task, raw cosine collapses to chance (~0.50 AUC / 0.25 FITB) under a
per-type confound while the learned projections recover it (~0.82 AUC / ~0.85
FITB) — confirming the harness and the "learning helps" claim. Whether
type-awareness beats a plain MLP is exactly the question the **real Polyvore**
run answers, and is where the Vasileva et al. result predicts a gain.

## 4. What didn't work (and what I changed)

- **First synthetic generator produced a non-separable task.** Positive and
  corrupted outfits had a pairwise-cosine gap of ~0.002 — the latent style
  signal was swamped by type offsets and noise, so the model trained to 0.50 AUC
  / chance FITB. I diagnosed it by measuring the raw separability directly, then
  rebalanced the generator (style-dominant, small type offsets) so a learnable
  signal exists. Lesson: verify your data has signal before blaming the model.
- **Too-clean synthetic data made the ablation vacuous** — every variant hit
  ~1.0 because the task was linearly separable, so raw cosine already "won." I
  added a harder mode (per-type orthogonal transforms + heavier noise) so the
  ablation actually distinguishes no-training from learned projections.
- **Model-load and request paths**: an earlier version loaded weights and ran
  unbounded external calls inside requests; moved model loading to startup
  (singleton) and bounded every I/O path so no request can hang.

## 5. System & engineering

- Pluggable embedding backend (real CLIP, or a deterministic offline stub) behind
  one interface, so the entire retrieval/ranking/API/UI stack is testable offline
  and runs unchanged on real CLIP via one env var.
- FAISS retrieval with persistence; FastAPI service with request tracing,
  structured errors, and a singleton model load.
- Interactive UI: drag-and-drop outfit builder with **live** model scoring +
  per-item leave-one-out contributions, and a 2D **embedding-space map** (PCA)
  that toggles between raw appearance and learned compatibility space.
- 19 automated tests (offline), including one that asserts the model *learns*
  above baseline; experiment tracking via Weights & Biases.

## 6. Limitations & next steps

- Compatibility is scored from item embeddings; it doesn't yet reason about
  formality/occasion or fine-grained color rules beyond what CLIP encodes.
- No garment segmentation yet — backgrounds/faces can leak into embeddings;
  adding a segmentation step would sharpen the representation.
- Next: harder negative mining (visually similar but incompatible), CLIP vs.
  SigLIP backbone comparison, and a human-feedback re-ranking loop.

## References
- Vasileva et al., *Learning Type-Aware Embeddings for Fashion Compatibility*, ECCV 2018 (Polyvore).
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021.
