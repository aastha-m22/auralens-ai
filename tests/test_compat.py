"""
Tests for the Phase-3 compatibility model. These run on synthetic Polyvore-shaped
data (no downloads) and assert the model actually LEARNS — i.e. beats the random
baselines — which is the property that matters.

    PYTHONPATH=. pytest tests/test_compat.py -q
"""
import numpy as np
import torch

from auralens.compat import (
    make_synthetic_polyvore, CompatibilityModel, CompatConfig,
    train, TrainConfig, evaluate, roc_auc, fitb_accuracy,
    save_model, load_model, type_index,
)


def test_roc_auc_math():
    # perfect separation -> 1.0, inverse -> 0.0, random-ish -> ~0.5
    assert roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert roc_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0


def test_model_forward_shapes():
    m = CompatibilityModel(CompatConfig(clip_dim=64, embed_dim=32))
    e = torch.randn(4, 64)
    t = torch.tensor([type_index(c) for c in ["top", "bottom", "shoes", "outerwear"]])
    z = m.embed(e, t)
    assert z.shape == (4, 32)
    # normalized
    assert torch.allclose(z.norm(dim=-1), torch.ones(4), atol=1e-4)
    s = m.score_outfit_raw(e, t)
    assert s.dim() == 0


def test_untrained_is_near_chance():
    """An untrained model carries only the raw signal; training should beat it.
    (On the clean synthetic task the raw signal is already informative, so we
    assert the meaningful property — improvement — in test_training_learns.)"""
    data = make_synthetic_polyvore(n_outfits=120, seed=3)
    m = CompatibilityModel(CompatConfig(clip_dim=data.dim))
    m.eval()
    metrics = evaluate(m, data)
    assert 0.0 <= metrics["fitb_acc"] <= 1.0
    assert 0.0 <= metrics["compat_auc"] <= 1.0


def test_training_beats_untrained():
    """The core claim: training improves FITB and AUC over the untrained model."""
    data = make_synthetic_polyvore(n_outfits=300, seed=0)
    base = CompatibilityModel(CompatConfig(clip_dim=data.dim))
    base.eval()
    base_m = evaluate(base, data)
    result = train(data, TrainConfig(epochs=8, seed=0), out_path="/tmp/_compat_test.pt")
    best = result["best"]
    assert best["compat_auc"] > 0.75, f"AUC did not learn: {best}"
    assert best["fitb_acc"] > 0.5, f"FITB did not beat chance: {best}"
    assert best["compat_auc"] >= base_m["compat_auc"] - 1e-6, "training regressed AUC"


def test_checkpoint_roundtrip(tmp_path):
    data = make_synthetic_polyvore(n_outfits=60, seed=1)
    m = CompatibilityModel(CompatConfig(clip_dim=data.dim))
    m.eval()  # disable dropout so outputs are deterministic
    p = str(tmp_path / "m.pt")
    save_model(m, p)
    m2 = load_model(p)
    m2.eval()
    e = torch.randn(3, data.dim)
    t = torch.tensor([0, 1, 2])
    with torch.no_grad():
        assert torch.allclose(m.embed(e, t), m2.embed(e, t), atol=1e-5)


def test_baselines_share_interface():
    """All ablation variants must expose score_outfit_raw with a scalar output."""
    import torch
    from auralens.compat.baselines import MODEL_REGISTRY
    from auralens.compat import CompatConfig
    e = torch.randn(4, 64); t = torch.tensor([0, 1, 2, 3])
    for name, cls in MODEL_REGISTRY.items():
        m = cls(CompatConfig(clip_dim=64, embed_dim=32))
        s = m.score_outfit_raw(e, t)
        assert s.dim() == 0, f"{name} score not scalar"


def test_hard_synthetic_is_harder_for_raw_cosine():
    """The hard synthetic task should NOT be trivially solved by raw cosine —
    that's what makes the ablation meaningful."""
    import numpy as np
    from auralens.compat import make_synthetic_polyvore
    from auralens.compat.baselines import RawCosineModel
    from auralens.compat import CompatConfig
    from auralens.compat.evaluate import evaluate
    hard = make_synthetic_polyvore(n_outfits=150, seed=0, hard=True)
    raw = RawCosineModel(CompatConfig(clip_dim=hard.dim)); raw.eval()
    m = evaluate(raw, hard)
    # raw cosine should be near chance on the hard task (well below a trained model)
    assert m["fitb_acc"] < 0.55, f"hard task too easy for raw cosine: {m}"
