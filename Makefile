.PHONY: install test demo train-synth train-real embed index run all-synth

install:
	pip install -r requirements.txt

test:
	AURALENS_EMBED_BACKEND=hash PYTHONPATH=. pytest tests/ -q

# --- offline pipeline demo (no weights needed) ---
demo:
	AURALENS_EMBED_BACKEND=hash PYTHONPATH=. python scripts/demo.py

# --- compatibility model ---
train-synth:                 # prove the training pipeline (synthetic data)
	AURALENS_EMBED_BACKEND=hash PYTHONPATH=. python scripts/train/train_compat.py --synthetic --epochs 20 --out ./data/compat_model.pt

train-real:                  # real Polyvore: set POLY=/path SPLIT=train EMB=embeddings.npy
	PYTHONPATH=. python scripts/train/train_compat.py --polyvore-root $(POLY) --split $(SPLIT) --embeddings $(EMB) --out ./data/compat_model.pt

embed:                       # compute CLIP embeddings for a real image dir: IMAGES=/path
	PYTHONPATH=. python scripts/train/embed_images.py --images $(IMAGES) --out ./data/clip_embeddings.npy

# --- retrieval index + server ---
demo-closet:  # build the varied demo closet for the interactive builder
	AURALENS_EMBED_BACKEND=hash PYTHONPATH=. python scripts/make_demo_closet.py

index:
	PYTHONPATH=. python scripts/build_index.py --images ./sample_data --out ./data/index

run:
	PYTHONPATH=. python -m auralens.api.app

# one command: train (synth) + index + serve, fully offline
all-synth: train-synth demo-closet
	AURALENS_EMBED_BACKEND=hash $(MAKE) run

ablation:                    # train all variants, print comparison table (synthetic)
	AURALENS_EMBED_BACKEND=hash PYTHONPATH=. python scripts/train/run_ablation.py --synthetic --hard --epochs 25 --n-outfits 800

ablation-real:               # real Polyvore: POLY=/path EMB=embeddings.npy
	PYTHONPATH=. python scripts/train/run_ablation.py --polyvore-root $(POLY) --split train --embeddings $(EMB) --epochs 30
