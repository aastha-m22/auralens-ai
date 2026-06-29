"""
scripts/train/run_ablation.py
=============================
Train every model variant under identical conditions and produce a comparison
table. This is the experiment that demonstrates the design choices are earned.

Synthetic (proves the harness):
    PYTHONPATH=. AURALENS_EMBED_BACKEND=hash python scripts/train/run_ablation.py --synthetic

Real Polyvore:
    PYTHONPATH=. python scripts/train/run_ablation.py \
        --polyvore-root /path/to/polyvore --split train --embeddings emb.npy

Writes results to ./data/ablation_results.json and prints a markdown table you
can paste straight into the README / writeup.
"""
import argparse, json, logging, time
from pathlib import Path

import numpy as np
import torch

from auralens.compat import make_synthetic_polyvore, PolyvoreData, TrainConfig
from auralens.compat.baselines import MODEL_REGISTRY
from auralens.compat.model import CompatConfig, type_index
from auralens.compat.data import split_outfits
from auralens.compat.evaluate import evaluate

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("ablation")


def _score_batch(model, data, id_lists, device):
    out = []
    for ids in id_lists:
        ids = [i for i in ids if i in data.embeddings]
        if len(ids) < 2:
            out.append(torch.tensor(0.0, device=device)); continue
        e = torch.from_numpy(np.stack([data.embeddings[i] for i in ids])).float().to(device)
        t = torch.tensor([type_index(data.meta[i].category) for i in ids], dtype=torch.long, device=device)
        out.append(model.score_outfit_raw(e, t))
    return torch.stack(out)


def train_variant(name, model, data, cfg, device="cpu"):
    import random
    rng = random.Random(cfg.seed)
    train_idx, val_idx = split_outfits(data, cfg.val_frac, cfg.seed)
    train_outfits = [data.outfits[i] for i in train_idx]
    val_data = PolyvoreData(embeddings=data.embeddings, meta=data.meta,
                            outfits=[data.outfits[i] for i in val_idx],
                            compat_pairs=data.compat_pairs, fitb=data.fitb, dim=data.dim)
    has_params = any(p.requires_grad for p in model.parameters() if p.numel() > 1)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def corrupt(outfit):
        ids = list(outfit.item_ids); pos = rng.randrange(len(ids))
        t = data.meta[ids[pos]].category
        pool = [iid for iid, m in data.meta.items() if m.category == t and iid not in ids]
        if not pool: return None
        ids[pos] = rng.choice(pool); return ids

    t0 = time.time()
    epochs = 1 if name == "raw_cosine" else cfg.epochs
    best = {"fitb_acc": -1, "compat_auc": 0}
    for epoch in range(1, epochs + 1):
        model.train(); rng.shuffle(train_outfits)
        for i in range(0, len(train_outfits), cfg.batch_outfits):
            batch = train_outfits[i:i + cfg.batch_outfits]
            pos = [list(o.item_ids) for o in batch]
            neg, keep = [], []
            for j, o in enumerate(batch):
                c = corrupt(o)
                if c: neg.append(c); keep.append(j)
            if not neg: continue
            pos = [pos[j] for j in keep]
            sp = _score_batch(model, data, pos, device)
            sn = _score_batch(model, data, neg, device)
            loss = torch.clamp(cfg.margin - (sp - sn), min=0).mean()
            if has_params:
                opt.zero_grad(); loss.backward(); opt.step()
        m = evaluate(model, val_data, device)
        if m["fitb_acc"] > best["fitb_acc"]:
            best = m
    best["train_seconds"] = round(time.time() - t0, 1)
    best["params"] = sum(p.numel() for p in model.parameters())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--polyvore-root"); ap.add_argument("--split", default="train")
    ap.add_argument("--embeddings"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n-outfits", type=int, default=600)
    ap.add_argument("--hard", action="store_true", help="harder synthetic task (per-type transforms)")
    ap.add_argument("--out", default="./data/ablation_results.json")
    args = ap.parse_args()

    if args.synthetic or not args.polyvore_root:
        data = make_synthetic_polyvore(n_outfits=args.n_outfits, hard=args.hard)
        dataset_name = f"synthetic{'-hard' if args.hard else ''} ({args.n_outfits} outfits)"
    else:
        data = PolyvoreData.from_dir(args.polyvore_root, args.split, args.embeddings)
        dataset_name = f"Polyvore {args.split}"

    cfg = TrainConfig(epochs=args.epochs)
    results = {}
    for name, cls in MODEL_REGISTRY.items():
        log.info("=== training %s ===", name)
        torch.manual_seed(cfg.seed)
        model = cls(CompatConfig(clip_dim=data.dim))
        results[name] = train_variant(name, model, data, cfg)
        log.info("%s: AUC %.4f FITB %.4f", name,
                 results[name]["compat_auc"], results[name]["fitb_acc"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": dataset_name, "epochs": args.epochs, "results": results}
    Path(args.out).write_text(json.dumps(payload, indent=2))

    # markdown table
    print(f"\n## Ablation — {dataset_name}\n")
    print("| Model | Params | Compat AUC | FITB Acc | Train (s) |")
    print("|---|--:|--:|--:|--:|")
    labels = {"raw_cosine": "Raw CLIP cosine (no training)",
              "mlp_projection": "MLP projection (no type-awareness)",
              "type_aware": "**Type-aware (ours)**"}
    for name in ["raw_cosine", "mlp_projection", "type_aware"]:
        r = results[name]
        print(f"| {labels[name]} | {r['params']:,} | {r['compat_auc']:.3f} | "
              f"{r['fitb_acc']:.3f} | {r['train_seconds']} |")
    print("\n(FITB random baseline = 0.25)")


if __name__ == "__main__":
    main()
