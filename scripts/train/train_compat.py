"""
Train the compatibility model.

Synthetic (offline, proves the pipeline):
    PYTHONPATH=. python scripts/train/train_compat.py --synthetic

Real Polyvore (on your machine, after downloading it + computing CLIP embeddings):
    PYTHONPATH=. python scripts/train/train_compat.py \
        --polyvore-root /path/to/polyvore --split train \
        --embeddings /path/to/clip_embeddings.npy
"""
import argparse, json, logging
from auralens.compat import make_synthetic_polyvore, PolyvoreData, train, TrainConfig, evaluate

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--polyvore-root"); ap.add_argument("--split", default="train")
    ap.add_argument("--embeddings"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="./data/compat_model.pt")
    ap.add_argument("--n-outfits", type=int, default=600)
    args = ap.parse_args()

    if args.synthetic or not args.polyvore_root:
        data = make_synthetic_polyvore(n_outfits=args.n_outfits)
    else:
        data = PolyvoreData.from_dir(args.polyvore_root, args.split, args.embeddings)

    result = train(data, TrainConfig(epochs=args.epochs), out_path=args.out)
    print("\n=== BEST ===")
    print(json.dumps(result["best"], indent=2))

if __name__ == "__main__":
    main()
