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
