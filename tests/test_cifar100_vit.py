"""Unit tests for the CIFAR-100 ViT supervised harness and hardened MetalTransformerES kernels."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import cifar100_ds as cds  # noqa: E402
import cifar100_vit as cv  # noqa: E402
import scale1b as s1b  # noqa: E402
import scale1b_el as s1el  # noqa: E402
from ies_rust import MetalTransformerES  # noqa: E402


def test_patchify_and_augment_deterministic() -> None:
    imgs = torch.randn(8, 3, 32, 32)
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    a1 = cv.augment_batch(imgs, g1)
    a2 = cv.augment_batch(imgs, g2)
    assert a1.shape == (8, 3, 32, 32)
    assert torch.equal(a1, a2)
    p = cv.patchify(a1)
    assert p.shape == (8, cv.SEQ_LEN, cv.PATCH_DIM)
    assert torch.isfinite(p).all()


def test_cosine_warmup_lr_endpoints() -> None:
    assert cv.cosine_warmup_lr(0, 100, 1e-3, 10) == pytest.approx(1e-4)
    assert cv.cosine_warmup_lr(9, 100, 1e-3, 10) == pytest.approx(1e-3)
    assert cv.cosine_warmup_lr(99, 100, 1e-3, 10) == pytest.approx(5e-5, rel=1e-3)


@pytest.mark.skipif(not MetalTransformerES.is_available(), reason="Apple Metal unavailable")
def test_metal_continuous_step_offset_and_hardened_adafactor() -> None:
    model, _, _ = s1b.init_model_paired("vision", 64, 2, 4, 10, 7, torch.device("cpu"), torch.bfloat16)
    eng = MetalTransformerES(False, 4, 64, 64, 2, 4, 10, 48)
    s1el.load_into_metal(eng, model)

    x_b = s1el.tensor_to_bf16_bytes(torch.randn(4, 64, 48, dtype=torch.bfloat16))
    y_b = np.array([0, 1, 2, 3], dtype=np.int32).tobytes()

    # Step offset=0, decay_cosine=False across 2 calls -> continuous AdamW step without NaN
    st1 = eng.train_epoch([x_b, x_b], [y_b, y_b], 5e-3, 3e-3, 0.01, 2, 0.02, False, 0)
    st2 = eng.train_epoch([x_b, x_b], [y_b, y_b], 5e-3, 3e-3, 0.01, 2, 0.02, False, 2)
    assert st1["backprop_steps"] == 0 and st2["backprop_steps"] == 0
    assert math.isfinite(float(st1["last_loss"])) and math.isfinite(float(st2["last_loss"]))

    # Extreme dh_L injected into local_update_with_dh must stay finite thanks to hardened Adafactor kernel
    feat = eng.forward_features(x_b, True)
    assert len(feat) == 4 * 64 * 64 * 2
    huge_dh = s1el.tensor_to_bf16_bytes(torch.full((4, 64, 64), 1e4, dtype=torch.bfloat16))
    eng.local_update_with_dh(huge_dh, 1e-2, 0.01)
    logits = eng.forward_eval(x_b)
    assert all(math.isfinite(v) for v in logits)


@pytest.mark.skipif(not MetalTransformerES.is_available(), reason="Apple Metal unavailable")
def test_metal_ds_boost_and_soft_targets() -> None:
    imgs = torch.randn(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    g1 = torch.Generator().manual_seed(99)
    aug_x, y_soft = cds.augment_batch_reg(imgs, labels, g1, num_classes=10, ls=0.1)
    assert aug_x.shape == (4, 3, 32, 32)
    assert y_soft.shape == (4, 10)
    assert torch.allclose(y_soft.sum(dim=-1), torch.ones(4), atol=1e-5)

    model, _, _ = s1b.init_model_paired("vision", 64, 2, 4, 10, 7, torch.device("cpu"), torch.bfloat16)
    eng = MetalTransformerES(False, 4, 64, 64, 2, 4, 10, 48)
    s1el.load_into_metal(eng, model)
    eng.enable_spatial_local(True, 1234)

    x_b = s1el.tensor_to_bf16_bytes(cv.patchify(aug_x).to(torch.bfloat16))
    y_hard_b = labels.to(torch.int32).numpy().tobytes()
    y_soft_b = y_soft.numpy().tobytes()

    st_hard = eng.train_epoch_spatial([x_b, x_b], [y_hard_b, y_hard_b], 1e-3, 1e-3, 0.05, 0)
    st_soft = eng.train_epoch_spatial_soft([x_b, x_b], [y_soft_b, y_soft_b], 1e-3, 1e-3, 0.05, 2)
    assert st_hard["backprop_steps"] == 0 and st_soft["backprop_steps"] == 0
    assert math.isfinite(float(st_hard["last_loss"])) and math.isfinite(float(st_soft["last_loss"]))
    logits = eng.forward_eval_ds(x_b)
    assert len(logits) == 4 * 10 and all(math.isfinite(v) for v in logits)
