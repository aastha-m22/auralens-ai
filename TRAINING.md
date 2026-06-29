# Training the compatibility model on real Polyvore

The synthetic pipeline proves the code is correct. The number that goes on your
resume comes from running it on the real **Polyvore** dataset. This is the part
that demonstrates genuine ML work — do it yourself; it's the point.

## 1. Get the data

Polyvore (Vasileva et al., 2018, "Learning Type-Aware Embeddings for Fashion
Compatibility") is the standard outfit-compatibility benchmark. Obtain the
`polyvore_outfits` release (images + metadata + the `train/valid/test` outfit
splits and the `compatibility_*.txt` / `fill_in_blank_*.json` benchmark files).
Place it as:

```
polyvore/
  images/<item_id>.jpg
  polyvore_item_metadata.json
  {train,valid,test}.json
  compatibility_{train,valid,test}.txt
  fill_in_blank_{train,valid,test}.json
```

## 2. Compute CLIP embeddings (one-time)

```bash
export AURALENS_EMBED_BACKEND=clip      # downloads CLIP weights on first run
make embed IMAGES=polyvore/images       # -> ./data/clip_embeddings.npy
```

This embeds every item image once and caches the vectors, so training is fast
and decoupled from the encoder. Use a GPU if you have one (Colab is fine).

## 3. Train + evaluate

```bash
make train-real POLY=polyvore SPLIT=train EMB=./data/clip_embeddings.npy
```

The trainer reports **compatibility AUC** and **fill-in-the-blank accuracy** on
the validation split each epoch and saves the best checkpoint to
`./data/compat_model.pt`. Turn on experiment tracking with:

```bash
AURALENS_WANDB=1 make train-real POLY=polyvore SPLIT=train EMB=./data/clip_embeddings.npy
```

## 4. What to expect (and put on your resume)

Published baselines on Polyvore land around **0.85–0.90 compatibility AUC** and
**~55–60% FITB accuracy** (random = 25%). You will NOT see the synthetic run's
1.0 — real compatibility is noisy and subjective, and that lower-but-honest
number is the impressive one. Report exactly what you measure, e.g.:

> *Fine-tuned a type-aware outfit-compatibility model on CLIP embeddings
> (Polyvore); achieved 0.88 compatibility AUC and 58% fill-in-the-blank accuracy
> (vs. 25% random), served via FAISS retrieval behind a FastAPI app.*

## 5. Serve it

The API auto-loads `./data/compat_model.pt` at startup, so:

```bash
make index        # build a FAISS index over a catalog (or your closet)
make run          # outfit suggestions now use the trained model
```

`/api/health` will show `"compat_engine": "trained"`.

## Ideas to go further (and stand out)
- Ablation: type-aware projection vs. a plain MLP — show the type conditioning
  helps (a real experiment with a table).
- Harder negatives: mine negatives that are visually similar but incompatible.
- Compare CLIP vs. SigLIP embeddings as the frozen backbone.
- Add the human-feedback loop (accept/reject → fine-tune the ranker).
