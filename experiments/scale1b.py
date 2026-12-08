"""1M -> 1.007B Transformer scaling study (Language & Vision):
Forward-Only ES (dfa_es, align_es) vs Backprop (adamw), Existing ES (mezo_es, ray_es), and Frozen Control (frozen_lh).

Strictly continuous bf16 weights on MPS (or CPU fallback for unit tests), zero autograd in all ES arms,
identical init_hash and ordered mini-batches per (domain, scale, seed), and leak-free cal_val / test_val splits.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_SHAKESPEARE = Path(os.environ.get("IES_SHAKESPEARE", "/Users/yeoul/holy/ternary-rs/input.txt"))
DEFAULT_CIFAR10 = Path(os.environ.get("IES_CIFAR10", "/Users/yeoul/holy/transfer-rs/data/cifar-10-binary.tar.gz"))

SEQ_LEN = 64
PATCH_DIM = 48  # 4x4 RGB patches -> 64 tokens per 32x32 CIFAR-10 image
BATCH_SIZE = 32
MAIN_STEPS = 120
EVAL_BATCHES = 64
CAL_SEED = 9001
HOLDOUT_SEEDS_SMALL = (101, 202, 303)
HOLDOUT_SEEDS_1B = (101, 202)
WEIGHT_DECAY = 0.01

METHODS = ("frozen_lh", "mezo_es", "ray_es", "dfa_es", "align_es", "adamw")
DOMAINS = ("language", "vision")


@dataclass(frozen=True)
class ScaleSpec:
    tag: str
    d: int
    L: int
    nhead: int
    cal_steps: int
    holdout_seeds: tuple[int, ...]


SCALES: tuple[ScaleSpec, ...] = (
    ScaleSpec("1M", 192, 2, 3, 120, HOLDOUT_SEEDS_SMALL),
    ScaleSpec("10M", 512, 3, 8, 120, HOLDOUT_SEEDS_SMALL),
    ScaleSpec("100M", 1024, 8, 16, 120, HOLDOUT_SEEDS_SMALL),
    ScaleSpec("300M", 1536, 11, 24, 60, HOLDOUT_SEEDS_SMALL),
    ScaleSpec("1B", 2048, 20, 32, 40, HOLDOUT_SEEDS_1B),
)
SCALE_BY_TAG = {s.tag: s for s in SCALES}


def get_device_dtype(force_cpu: bool = False) -> tuple[torch.device, torch.dtype]:
    if not force_cpu and torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def sync_and_clear(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


class MemoryTracker:
    def __init__(self, device: torch.device):
        self.device = device
        self.peak_alloc = 0
        self.peak_driver = 0

    def sample(self) -> None:
        if self.device.type == "mps":
            a = torch.mps.current_allocated_memory()
            d = torch.mps.driver_allocated_memory()
            if a > self.peak_alloc:
                self.peak_alloc = a
            if d > self.peak_driver:
                self.peak_driver = d

    @property
    def peak_alloc_gb(self) -> float:
        return self.peak_alloc / 1e9

    @property
    def peak_driver_gb(self) -> float:
        return self.peak_driver / 1e9


# ---------------------------------------------------------------------------
# Datasets (strict 3-way leak-free splits: train / cal_val / test_val)
# ---------------------------------------------------------------------------


def load_shakespeare(path: Path = DEFAULT_SHAKESPEARE) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = len(data)
    n_train = int(0.8 * n)
    n_cal = int(0.9 * n)
    return {
        "train": data[:n_train],
        "cal_val": data[n_train:n_cal],
        "test_val": data[n_cal:],
        "num_classes": len(chars),
        "sha256": sha256,
    }


def load_cifar10(path: Path = DEFAULT_CIFAR10) -> dict[str, Any]:
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    train_x, train_y, test_x, test_y = [], [], [], []
    with tarfile.open(path, "r:gz") as tf:
        members = sorted(tf.getmembers(), key=lambda m: m.name)
        for member in members:
            name = Path(member.name).name
            if name.startswith("data_batch_") and name.endswith(".bin"):
                fobj = tf.extractfile(member)
                assert fobj is not None
                raw = np.frombuffer(fobj.read(), dtype=np.uint8).reshape(-1, 3073)
                train_y.append(raw[:, 0])
                train_x.append(raw[:, 1:].reshape(-1, 3, 32, 32))
            elif name == "test_batch.bin":
                fobj = tf.extractfile(member)
                assert fobj is not None
                raw = np.frombuffer(fobj.read(), dtype=np.uint8).reshape(-1, 3073)
                test_y.append(raw[:, 0])
                test_x.append(raw[:, 1:].reshape(-1, 3, 32, 32))

    X_tr_all = np.concatenate(train_x, axis=0).astype(np.float32) / 255.0
    Y_tr_all = np.concatenate(train_y, axis=0).astype(np.int64)
    X_te = np.concatenate(test_x, axis=0).astype(np.float32) / 255.0
    Y_te = np.concatenate(test_y, axis=0).astype(np.int64)

    # Fit normalization strictly on train split (first 45,000 images)
    mean = X_tr_all[:45000].mean(axis=(0, 2, 3), keepdims=True)
    std = X_tr_all[:45000].std(axis=(0, 2, 3), keepdims=True)
    X_tr_all = (X_tr_all - mean) / std
    X_te = (X_te - mean) / std

    def patchify(arr: np.ndarray) -> torch.Tensor:
        n = arr.shape[0]
        p = arr.reshape(n, 3, 8, 4, 8, 4).transpose(0, 2, 4, 1, 3, 5).reshape(n, SEQ_LEN, PATCH_DIM)
        return torch.from_numpy(np.ascontiguousarray(p))

    X_tr_p = patchify(X_tr_all)
    Y_tr_t = torch.from_numpy(Y_tr_all)
    X_te_p = patchify(X_te)
    Y_te_t = torch.from_numpy(Y_te)
    return {
        "train": (X_tr_p[:45000], Y_tr_t[:45000]),
        "cal_val": (X_tr_p[45000:], Y_tr_t[45000:]),
        "test_val": (X_te_p, Y_te_t),
        "num_classes": 10,
        "sha256": sha256,
    }


def make_batches(
    domain: str,
    split_data: Any,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    rng = torch.Generator().manual_seed(seed)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    if domain == "language":
        data: torch.Tensor = split_data
        max_start = len(data) - seq_len - 1
        for _ in range(n_batches):
            starts = torch.randint(0, max_start, (batch_size,), generator=rng)
            x = torch.stack([data[s : s + seq_len] for s in starts]).to(device)
            y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts]).to(device)
            batches.append((x, y))
    else:
        X, Y = split_data
        n = X.size(0)
        for _ in range(n_batches):
            idx = torch.randint(0, n, (batch_size,), generator=rng)
            batches.append((X[idx].to(device, dtype=dtype), Y[idx].to(device)))
    return batches


# ---------------------------------------------------------------------------
# Unified Pre-LN Transformer Architecture (Language Causal LM & Vision ViT)
# ---------------------------------------------------------------------------


def gelu_deriv(x: torch.Tensor) -> torch.Tensor:
    inv_sqrt2 = 0.7071067811865476
    inv_sqrt2pi = 0.3989422804014327
    xf = x.float()
    cdf = 0.5 * (1.0 + torch.erf(xf * inv_sqrt2))
    pdf = torch.exp(-0.5 * xf * xf) * inv_sqrt2pi
    return (cdf + xf * pdf).to(x.dtype)


class ExplicitBlock(nn.Module):
    def __init__(self, d: int, nhead: int, is_causal: bool, res_scale: float):
        super().__init__()
        self.d = d
        self.nhead = nhead
        self.d_head = d // nhead
        self.is_causal = is_causal
        self.res_scale = res_scale
        self.ln1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, d = h.shape
        x1 = self.ln1(h)
        q = self.q_proj(x1).view(B, T, self.nhead, self.d_head).transpose(1, 2)
        k = self.k_proj(x1).view(B, T, self.nhead, self.d_head).transpose(1, 2)
        v = self.v_proj(x1).view(B, T, self.nhead, self.d_head).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, d)
        h_mid = h + self.res_scale * self.o_proj(ctx)
        x2 = self.ln2(h_mid)
        a = F.gelu(self.fc1(x2))
        return h_mid + self.res_scale * self.fc2(a)


class UnifiedTransformer(nn.Module):
    def __init__(
        self,
        domain: str,
        d: int,
        L: int,
        nhead: int,
        num_classes: int,
        seq_len: int = SEQ_LEN,
        patch_dim: int = PATCH_DIM,
    ):
        super().__init__()
        self.domain = domain
        self.d = d
        self.L = L
        self.nhead = nhead
        self.num_classes = num_classes
        self.is_causal = domain == "language"
        res_scale = 1.0 / math.sqrt(2.0 * L)
        if domain == "language":
            self.in_proj: nn.Module = nn.Embedding(num_classes, d)
        else:
            self.in_proj = nn.Linear(patch_dim, d, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        self.blocks = nn.ModuleList([ExplicitBlock(d, nhead, self.is_causal, res_scale) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, num_classes, bias=True)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.in_proj(x) + self.pos[:, : x.size(1)]

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        h = self.ln_f(h)
        if self.domain == "vision":
            h = h.mean(dim=1)
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        return self.readout(h)


def init_model_paired(
    domain: str,
    d: int,
    L: int,
    nhead: int,
    num_classes: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    seq_len: int = SEQ_LEN,
) -> tuple[UnifiedTransformer, str, int]:
    """Deterministically build and initialize a paired model directly in target dtype (low memory at 1B)
    and return (model, sha256 init_hash, param_count)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Build on CPU directly in target dtype so 1B takes only 2 GB RAM, never 4+ GB!
    with torch.no_grad():
        prev_dtype = torch.get_default_dtype()
        # Note: LayerNorm/Linear can be created in float32 on meta/cpu or cast layer-by-layer.
        # Construct in target dtype directly when supported (bf16 supported on CPU in PyTorch 2.x).
        model = UnifiedTransformer(domain, d, L, nhead, num_classes, seq_len=seq_len)
        model.to(dtype=dtype)

        def fill_normal(t: torch.Tensor, std: float) -> None:
            buf = torch.empty(t.shape, dtype=torch.float32)
            buf.normal_(0.0, std, generator=gen)
            t.copy_(buf.to(dtype))

        if domain == "language":
            fill_normal(model.in_proj.weight, 0.02)
        else:
            fill_normal(model.in_proj.weight, 1.0 / math.sqrt(model.in_proj.in_features))
        fill_normal(model.pos, 0.02)
        for blk in model.blocks:
            blk.ln1.weight.fill_(1.0)
            blk.ln1.bias.zero_()
            blk.ln2.weight.fill_(1.0)
            blk.ln2.bias.zero_()
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.fc1, blk.fc2):
                fill_normal(lin.weight, 1.0 / math.sqrt(lin.in_features))
        model.ln_f.weight.fill_(1.0)
        model.ln_f.bias.zero_()
        model.head.weight.zero_()
        model.head.bias.zero_()
        torch.set_default_dtype(prev_dtype)

        # Deterministic hash over all parameters (exact bit-level representation)
        h = hashlib.sha256()
        n_params = 0
        for name, p in model.named_parameters():
            n_params += p.numel()
            h.update(name.encode("utf-8"))
            h.update(str(tuple(p.shape)).encode("utf-8"))
            if p.dtype == torch.bfloat16:
                raw = p.view(torch.uint16).contiguous().numpy().tobytes()
            else:
                raw = p.contiguous().numpy().tobytes()
            h.update(raw)
        init_hash = h.hexdigest()[:16]

    model = model.to(device=device, dtype=dtype)
    return model, init_hash, n_params


def compute_loss_acc(logits: torch.Tensor, y: torch.Tensor, domain: str) -> tuple[torch.Tensor, float]:
    if domain == "language":
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        acc = (logits.argmax(dim=-1) == y).float().mean().item()
    else:
        loss = F.cross_entropy(logits.float(), y)
        acc = (logits.argmax(dim=-1) == y).float().mean().item()
    return loss, acc


@torch.no_grad()
def evaluate_model(
    model: UnifiedTransformer,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    domain: str,
) -> tuple[float, float]:
    tot_l, tot_a = 0.0, 0.0
    for x, y in batches:
        logits = model(x)
        loss, acc = compute_loss_acc(logits, y, domain)
        tot_l += loss.item()
        tot_a += acc
    n = max(1, len(batches))
    return tot_l / n, tot_a / n


def cosine_factor(step_idx: int, total_steps: int) -> float:
    prog = step_idx / max(1, total_steps - 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def newton_1d_ce(z0_f: torch.Tensor, dz_f: torch.Tensor, y_flat: torch.Tensor, a_max: float = 1.0, n_iters: int = 6) -> float:
    """Exact 1D damped Newton minimization of CE(z0 + alpha * dz, y) over [0, a_max] in fp32."""
    dz_scale = dz_f.abs().max().item()
    if dz_scale < 1e-8 or not math.isfinite(dz_scale):
        return 0.0
    a = 0.0
    n = z0_f.size(0)
    idx = torch.arange(n, device=z0_f.device)
    dz_y = dz_f[idx, y_flat]
    best_a = 0.0
    best_l = F.cross_entropy(z0_f, y_flat).item()
    for _ in range(n_iters):
        z = z0_f + a * dz_f
        p = F.softmax(z, dim=-1)
        p_dz = (p * dz_f).sum(dim=-1)
        g = (p_dz - dz_y).mean().item()
        p_dz2 = (p * dz_f * dz_f).sum(dim=-1)
        h = (p_dz2 - p_dz * p_dz).mean().item()
        if not math.isfinite(g) or not math.isfinite(h) or h <= 1e-12:
            break
        step = -g / (h + 1e-8)
        a_new = max(0.0, min(a_max, a + step))
        l_new = F.cross_entropy(z0_f + a_new * dz_f, y_flat).item()
        if l_new < best_l:
            best_l = l_new
            best_a = a_new
        if abs(a_new - a) < 1e-4:
            break
        a = a_new
    return best_a


# ---------------------------------------------------------------------------
# Six Paired Optimizers (5 strictly @torch.no_grad() + 1 full backprop AdamW)
# ---------------------------------------------------------------------------


@torch.no_grad()
def train_frozen_lh(
    model: UnifiedTransformer,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    lr_head: float,
    wd: float,
    mem: MemoryTracker,
) -> dict[str, Any]:
    device = model.head.weight.device
    dtype = model.head.weight.dtype
    m_w = torch.zeros_like(model.head.weight, dtype=torch.float32)
    v_w = torch.zeros_like(model.head.weight, dtype=torch.float32)
    m_b = torch.zeros_like(model.head.bias, dtype=torch.float32)
    v_b = torch.zeros_like(model.head.bias, dtype=torch.float32)
    b1, b2, eps = 0.9, 0.999, 1e-8
    n_steps = len(train_batches)
    for step, (x, y) in enumerate(train_batches, 1):
        lr_cur = lr_head * cosine_factor(step - 1, n_steps)
        h = model.embed(x)
        for blk in model.blocks:
            h = blk(h)
        hf = model.ln_f(h)
        if model.domain == "vision":
            hf_f = hf.mean(dim=1).float()
            yf = y
        else:
            hf_f = hf.reshape(-1, model.d).float()
            yf = y.reshape(-1)
        logits = hf_f @ model.head.weight.float().T + model.head.bias.float()
        p = F.softmax(logits, dim=-1)
        p[torch.arange(yf.size(0), device=device), yf] -= 1.0
        e = p / yf.size(0)
        gw = e.T @ hf_f
        gb = e.sum(dim=0)
        m_w = b1 * m_w + (1 - b1) * gw
        v_w = b2 * v_w + (1 - b2) * (gw * gw)
        m_b = b1 * m_b + (1 - b1) * gb
        v_b = b2 * v_b + (1 - b2) * (gb * gb)
        bc1, bc2 = 1.0 - b1**step, 1.0 - b2**step
        w = model.head.weight.float() * (1.0 - lr_cur * wd) - lr_cur * (m_w / bc1) / (torch.sqrt(v_w / bc2) + eps)
        b = model.head.bias.float() - lr_cur * (m_b / bc1) / (torch.sqrt(v_b / bc2) + eps)
        model.head.weight.copy_(w.to(dtype))
        model.head.bias.copy_(b.to(dtype))
        mem.sample()
    return {"forward_equivs": float(n_steps), "backprop_steps": 0, "tr_accept_rate": None}


@torch.no_grad()
def train_mezo_es(
    model: UnifiedTransformer,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    lr: float,
    wd: float,
    mem: MemoryTracker,
    seed: int,
    eps_zo: float = 1e-2,
) -> dict[str, Any]:
    device = model.head.weight.device
    dtype = model.head.weight.dtype
    params = list(model.parameters())
    n_steps = len(train_batches)
    for step, (x, y) in enumerate(train_batches):
        lr_cur = lr * cosine_factor(step, n_steps)
        rseed = seed * 100003 + step * 17 + 7
        gen = torch.Generator(device=device).manual_seed(rseed)
        for p in params:
            z = torch.randn(p.shape, generator=gen, device=device, dtype=dtype)
            p.add_(z, alpha=eps_zo)
        l_pos, _ = compute_loss_acc(model(x), y, model.domain)
        mem.sample()

        gen = torch.Generator(device=device).manual_seed(rseed)
        for p in params:
            z = torch.randn(p.shape, generator=gen, device=device, dtype=dtype)
            p.add_(z, alpha=-2.0 * eps_zo)
        l_neg, _ = compute_loss_acc(model(x), y, model.domain)

        g_hat = (l_pos.item() - l_neg.item()) / (2.0 * eps_zo)
        g_hat = max(-10.0, min(10.0, g_hat)) if math.isfinite(g_hat) else 0.0

        gen = torch.Generator(device=device).manual_seed(rseed)
        for p in params:
            z = torch.randn(p.shape, generator=gen, device=device, dtype=dtype)
            p.add_(z, alpha=eps_zo)
            if wd > 0.0 and p.ndim >= 2:
                p.mul_(1.0 - lr_cur * wd)
            p.add_(z, alpha=-lr_cur * g_hat)
        mem.sample()
    return {"forward_equivs": float(2 * n_steps), "backprop_steps": 0, "tr_accept_rate": None}


@torch.no_grad()
def train_ray_es(
    model: UnifiedTransformer,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    eps_ray: float,
    wd: float,
    mem: MemoryTracker,
    seed: int,
    k_rays: int = 2,
    a_max: float = 1.0,
) -> dict[str, Any]:
    """Existing BehaviorES output-recombination scaled to 1B via seed-regenerated in-place parameter blocks."""
    device = model.head.weight.device
    dtype = model.head.weight.dtype
    params = list(model.parameters())
    n_steps = len(train_batches)
    accepted = 0
    for step, (x, y) in enumerate(train_batches):
        eps_cur = eps_ray * cosine_factor(step, n_steps)
        yf = y.reshape(-1) if model.domain == "language" else y
        z0 = model(x)
        z0_f = z0.reshape(-1, z0.size(-1)).float()
        dzs = []
        rseeds = []
        for k in range(k_rays):
            rs = seed * 200003 + step * 31 + k + 11
            rseeds.append(rs)
            gen = torch.Generator(device=device).manual_seed(rs)
            for idx, p in enumerate(params):
                if idx % k_rays == k:
                    z = torch.randn(p.shape, generator=gen, device=device, dtype=dtype)
                    p.add_(z, alpha=eps_cur)
            zk = model(x)
            dzs.append(zk.reshape(-1, zk.size(-1)).float() - z0_f)
            mem.sample()
            gen = torch.Generator(device=device).manual_seed(rs)
            for idx, p in enumerate(params):
                if idx % k_rays == k:
                    z = torch.randn(p.shape, generator=gen, device=device, dtype=dtype)
                    p.add_(z, alpha=-eps_cur)

        n = z0_f.size(0)
        ar = torch.arange(n, device=device)
        D = torch.stack(dzs, dim=0)
        D_y = D[:, ar, yf]
        a = torch.zeros(k_rays, device=device, dtype=torch.float32)
        best_a = a.clone()
        l0 = F.cross_entropy(z0_f, yf).item()
        best_l = l0
        for _ in range(6):
            z_cur = z0_f + torch.einsum("k,knc->nc", a, D)
            p = F.softmax(z_cur, dim=-1)
            pD = torch.einsum("nc,knc->kn", p, D)
            g = (pD - D_y).mean(dim=1)
            H = torch.einsum("nc,knc,jnc->kj", p, D, D) / n - (pD @ pD.T) / n
            H = H + 1e-4 * torch.eye(k_rays, device=device)
            try:
                step_a = -torch.linalg.solve(H, g)
            except RuntimeError:
                break
            a_new = torch.clamp(a + step_a, -a_max, a_max)
            l_new = F.cross_entropy(z0_f + torch.einsum("k,knc->nc", a_new, D), yf).item()
            if math.isfinite(l_new) and l_new < best_l:
                best_l = l_new
                best_a = a_new.clone()
            a = a_new

        if best_l < l0:
            accepted += 1
        for k in range(k_rays):
            ak = best_a[k].item()
            if abs(ak) > 1e-6:
                gen = torch.Generator(device=device).manual_seed(rseeds[k])
                for idx, p in enumerate(params):
                    if idx % k_rays == k:
                        z = torch.randn(p.shape, generator=gen, device=device, dtype=dtype)
                        if wd > 0.0 and p.ndim >= 2:
                            p.mul_(1.0 - 1e-4 * wd)
                        p.add_(z, alpha=ak * eps_cur)
        mem.sample()
    return {
        "forward_equivs": float((k_rays + 1) * n_steps),
        "backprop_steps": 0,
        "tr_accept_rate": accepted / max(1, n_steps),
    }


@torch.no_grad()
def train_local_es(
    model: UnifiedTransformer,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    mode: str,
    lr_trunk: float,
    lr_head: float,
    wd: float,
    mem: MemoryTracker,
    seed: int,
    tr_tol: float = 0.02,
) -> dict[str, Any]:
    """Forward-only Local-Feedback + ES Trust-Region (`dfa_es` or `align_es`).
    Strictly ZERO autograd, ZERO inter-layer backpropagation, O(1) depth activation memory.
      - dfa_es: fixed random feedback B_h, B_mlp[s], B_v[s] (ZERO weight transport!), per-block aux heads.
      - align_es: shared readout W_head^T + block-local fc2/o_proj only (ZERO inter-layer backprop).
    Both use O(d) factorized Adafactor + bf16 momentum and sub-block ES forward Trust-Region verification.
    """
    assert mode in ("dfa_es", "align_es")
    device = model.head.weight.device
    dtype = model.head.weight.dtype
    L, d, C = model.L, model.d, model.num_classes
    n_steps = len(train_batches)
    shared_head = mode == "align_es"

    if not shared_head:
        aux_w = [torch.zeros(C, d, device=device, dtype=torch.float32) for _ in range(L)]
        aux_b = [torch.zeros(C, device=device, dtype=torch.float32) for _ in range(L)]
        aux_mw = [torch.zeros_like(w) for w in aux_w]
        aux_vw = [torch.zeros_like(w) for w in aux_w]
        aux_mb = [torch.zeros_like(b) for b in aux_b]
        aux_vb = [torch.zeros_like(b) for b in aux_b]
    else:
        aux_w = aux_b = aux_mw = aux_vw = aux_mb = aux_vb = []

    if mode == "dfa_es":
        gen_b = torch.Generator(device=device).manual_seed(seed * 7919 + 777)
        B_h = torch.randn(C, d, generator=gen_b, device=device, dtype=dtype) / math.sqrt(C)
        B_mlp = [torch.randn(C, 4 * d, generator=gen_b, device=device, dtype=dtype) / math.sqrt(C) for _ in range(L)]
        B_v = [torch.randn(C, d, generator=gen_b, device=device, dtype=dtype) / math.sqrt(C) for _ in range(L)]
    else:
        B_h = None
        B_mlp = []
        B_v = []

    af_state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    mom_state: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.ndim == 2 and name != "head.weight":
            af_state[name] = (
                torch.ones(p.size(0), device=device, dtype=torch.float32) * 1e-6,
                torch.ones(p.size(1), device=device, dtype=torch.float32) * 1e-6,
            )
            mom_state[name] = torch.zeros_like(p, dtype=dtype)

    def precond(name: str, W: torch.Tensor, G: torch.Tensor, lr_cur: float) -> torch.Tensor | None:
        Gf = G.float()
        r, c = af_state[name]
        g2 = Gf * Gf + 1e-10
        r.mul_(0.95).add_(g2.mean(dim=1), alpha=0.05)
        c.mul_(0.95).add_(g2.mean(dim=0), alpha=0.05)
        denom = torch.sqrt((r[:, None] * c[None, :]) / r.mean().clamp_min(1e-12)).clamp_min(1e-8)
        U = Gf / denom
        mb = mom_state[name]
        mb.mul_(0.85).add_(U.to(dtype), alpha=0.15)
        Uf = mb.float()
        u_rms = Uf.pow(2).mean().sqrt().item()
        if u_rms < 1e-12 or not math.isfinite(u_rms):
            return None
        scale = lr_cur / (math.sqrt(W.size(1)) * max(1.0, u_rms))
        return (Uf * (-scale)).to(dtype)

    hm_w = torch.zeros_like(model.head.weight, dtype=torch.float32)
    hv_w = torch.zeros_like(model.head.weight, dtype=torch.float32)
    hm_b = torch.zeros_like(model.head.bias, dtype=torch.float32)
    hv_b = torch.zeros_like(model.head.bias, dtype=torch.float32)
    b1, b2, eps = 0.9, 0.999, 1e-8
    causal_mask: torch.Tensor | None = None

    def get_ro(s: int, ht: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hn = F.layer_norm(ht, (d,))
        feat = hn.mean(dim=1) if model.domain == "vision" else hn.reshape(-1, d)
        w = model.head.weight.float() if shared_head else aux_w[s]
        b = model.head.bias.float() if shared_head else aux_b[s]
        return feat, feat.float() @ w.T + b, w

    def loc_err(z0: torch.Tensor, yf: torch.Tensor, B_sz: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
        p0 = F.softmax(z0, dim=-1)
        p0[torch.arange(yf.size(0), device=device), yf] -= 1.0
        p0.div_(yf.size(0))
        if model.domain == "language":
            et = p0.view(B_sz, T, C).to(dtype)
        else:
            et = (p0[:, None, :] / T).expand(B_sz, T, C).to(dtype)
        return p0, et

    subblock_fwds = 0.0
    tr_total = 0
    tr_accept = 0
    mem.sample()

    for step, (x, y) in enumerate(train_batches, 1):
        lr_cur = lr_trunk * cosine_factor(step - 1, n_steps)
        bc1, bc2 = 1.0 - b1**step, 1.0 - b2**step
        yf = y.reshape(-1) if model.domain == "language" else y
        h = model.embed(x)
        B_sz, T, _ = h.shape
        N_tok = B_sz * T
        if causal_mask is None and model.is_causal:
            causal_mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

        if step == 1 and shared_head:
            ht = h
            for blk in model.blocks:
                ht = blk(ht)
            subblock_fwds += 2.0 * L
            hf = model.ln_f(ht)
            hf_f = hf.mean(dim=1).float() if model.domain == "vision" else hf.reshape(-1, d).float()
            ef, _ = loc_err(hf_f @ model.head.weight.float().T + model.head.bias.float(), yf, B_sz, T)
            gw, gb = ef.T @ hf_f, ef.sum(dim=0)
            hm_w = b1 * hm_w + (1 - b1) * gw
            hv_w = b2 * hv_w + (1 - b2) * (gw * gw)
            hm_b = b1 * hm_b + (1 - b1) * gb
            hv_b = b2 * hv_b + (1 - b2) * (gb * gb)
            model.head.weight.copy_(
                (model.head.weight.float() - lr_head * (hm_w / bc1) / (torch.sqrt(hv_w / bc2) + eps)).to(dtype)
            )
            model.head.bias.copy_(
                (model.head.bias.float() - lr_head * (hm_b / bc1) / (torch.sqrt(hv_b / bc2) + eps)).to(dtype)
            )
            mem.sample()
            continue

        # 0) Forward-only update of input embedding / patch_proj + pos
        if step > 1:
            _, ze, wr = get_ro(0, h)
            _, et0 = loc_err(ze, yf, B_sz, T)
            dh0 = (et0 @ B_h) if mode == "dfa_es" else (et0 @ wr.to(dtype))
            if model.domain == "language":
                ge = torch.zeros_like(model.in_proj.weight, dtype=torch.float32)
                ge.index_add_(0, x.reshape(-1), dh0.reshape(N_tok, d).float())
                dWe = precond("in_proj.weight", model.in_proj.weight, ge, lr_cur * 2.0)
                if dWe is not None:
                    model.in_proj.weight.add_(dWe)
            else:
                gi = dh0.reshape(N_tok, d).T @ x.reshape(N_tok, -1)
                dWi = precond("in_proj.weight", model.in_proj.weight, gi, lr_cur * 2.0)
                if dWi is not None:
                    if wd > 0.0:
                        model.in_proj.weight.mul_(1.0 - lr_cur * wd)
                    model.in_proj.weight.add_(dWi)
            gp = dh0.float().sum(dim=0, keepdim=True)
            gn = gp.norm().item()
            if gn > 1e-12 and math.isfinite(gn):
                model.pos[:, :T].add_(gp.to(dtype), alpha=-(lr_cur * 0.5 * math.sqrt(T)) / gn)
            h = model.embed(x)

        # 1) Layer-by-layer streaming block updates (O(1) activation depth!)
        for s, blk in enumerate(model.blocks):
            rs = blk.res_scale
            pfx = f"blocks.{s}"

            # ---- Attention sub-block ----
            x1 = blk.ln1(h)
            q = blk.q_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
            k = blk.k_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
            v = blk.v_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(blk.d_head))
            if blk.is_causal:
                assert causal_mask is not None
                sc = sc.masked_fill(causal_mask, float("-inf"))
            attn = F.softmax(sc.float(), dim=-1).to(dtype)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B_sz, T, d)
            h_mid = h + rs * blk.o_proj(ctx)
            subblock_fwds += 1.0

            _, z0_a, wr = get_ro(s, h_mid)
            _, et = loc_err(z0_a, yf, B_sz, T)
            dh = (et @ B_h) if mode == "dfa_es" else (et @ wr.to(dtype))
            dctx = (et @ B_v[s]) if mode == "dfa_es" else (dh @ blk.o_proj.weight)
            x1_2d = x1.reshape(N_tok, d)
            g_o = (dh.reshape(N_tok, d).T @ ctx.reshape(N_tok, d)) * rs
            dctx_h = dctx.view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
            g_v = (
                torch.matmul(attn.transpose(-2, -1), dctx_h).transpose(1, 2).contiguous().view(N_tok, d).T @ x1_2d
            ) * rs
            dA = torch.matmul(dctx_h, v.transpose(-2, -1))
            dS = (attn * (dA - (dA * attn).sum(dim=-1, keepdim=True))) / math.sqrt(blk.d_head)
            g_q = (torch.matmul(dS, k).transpose(1, 2).contiguous().view(N_tok, d).T @ x1_2d) * rs
            g_k = (torch.matmul(dS.transpose(-2, -1), q).transpose(1, 2).contiguous().view(N_tok, d).T @ x1_2d) * rs
            del q, k, v, sc, attn, ctx, dh, dctx, dctx_h, dA, dS

            adirs = [
                (blk.o_proj.weight, precond(f"{pfx}.o_proj.weight", blk.o_proj.weight, g_o, lr_cur)),
                (blk.v_proj.weight, precond(f"{pfx}.v_proj.weight", blk.v_proj.weight, g_v, lr_cur)),
                (blk.q_proj.weight, precond(f"{pfx}.q_proj.weight", blk.q_proj.weight, g_q, lr_cur)),
                (blk.k_proj.weight, precond(f"{pfx}.k_proj.weight", blk.k_proj.weight, g_k, lr_cur)),
            ]
            del g_o, g_v, g_q, g_k
            for W, dW in adirs:
                if dW is not None:
                    if wd > 0.0:
                        W.mul_(1.0 - lr_cur * wd)
                    W.add_(dW)

            # ES Trust-Region verification probe (fast fused SDPA)
            q2 = blk.q_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
            k2 = blk.k_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
            v2 = blk.v_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
            c2 = (
                F.scaled_dot_product_attention(q2, k2, v2, is_causal=blk.is_causal)
                .transpose(1, 2)
                .contiguous()
                .view(B_sz, T, d)
            )
            h_mid_p = h + rs * blk.o_proj(c2)
            subblock_fwds += 1.0
            del q2, k2, v2, c2
            _, z1_a, _ = get_ro(s, h_mid_p)
            tr_total += 1
            if F.cross_entropy(z1_a, yf).item() <= F.cross_entropy(z0_a, yf).item() + tr_tol:
                tr_accept += 1
                h_mid = h_mid_p
            else:
                alpha = newton_1d_ce(z0_a, z1_a - z0_a, yf, a_max=1.0)
                for W, dW in adirs:
                    if dW is not None:
                        W.add_(dW, alpha=alpha - 1.0)
                if alpha > 1e-4:
                    q2 = blk.q_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
                    k2 = blk.k_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
                    v2 = blk.v_proj(x1).view(B_sz, T, blk.nhead, blk.d_head).transpose(1, 2)
                    c2 = (
                        F.scaled_dot_product_attention(q2, k2, v2, is_causal=blk.is_causal)
                        .transpose(1, 2)
                        .contiguous()
                        .view(B_sz, T, d)
                    )
                    h_mid = h + rs * blk.o_proj(c2)
                    subblock_fwds += 1.0
                    del q2, k2, v2, c2
            del x1, adirs, h_mid_p

            # ---- MLP sub-block ----
            x2 = blk.ln2(h_mid)
            u = blk.fc1(x2)
            a = F.gelu(u)
            h_out = h_mid + rs * blk.fc2(a)
            subblock_fwds += 1.0

            feat_m, z0_m, wr = get_ro(s, h_out)
            ef_m, et_m = loc_err(z0_m, yf, B_sz, T)
            dh_m = (et_m @ B_h) if mode == "dfa_es" else (et_m @ wr.to(dtype))
            du_m = ((et_m @ B_mlp[s]) if mode == "dfa_es" else (dh_m @ blk.fc2.weight)) * gelu_deriv(u)
            g_fc2 = (dh_m.reshape(N_tok, d).T @ a.reshape(N_tok, 4 * d)) * rs
            g_fc1 = (du_m.reshape(N_tok, 4 * d).T @ x2.reshape(N_tok, d)) * rs
            del u, a, dh_m, du_m

            mdirs = [
                (blk.fc2.weight, precond(f"{pfx}.fc2.weight", blk.fc2.weight, g_fc2, lr_cur)),
                (blk.fc1.weight, precond(f"{pfx}.fc1.weight", blk.fc1.weight, g_fc1, lr_cur)),
            ]
            del g_fc2, g_fc1
            for W, dW in mdirs:
                if dW is not None:
                    if wd > 0.0:
                        W.mul_(1.0 - lr_cur * wd)
                    W.add_(dW)

            h_out_p = h_mid + rs * blk.fc2(F.gelu(blk.fc1(x2)))
            subblock_fwds += 1.0
            _, z1_m, _ = get_ro(s, h_out_p)
            tr_total += 1
            if F.cross_entropy(z1_m, yf).item() <= F.cross_entropy(z0_m, yf).item() + tr_tol:
                tr_accept += 1
                h_out = h_out_p
            else:
                alpha = newton_1d_ce(z0_m, z1_m - z0_m, yf, a_max=1.0)
                for W, dW in mdirs:
                    if dW is not None:
                        W.add_(dW, alpha=alpha - 1.0)
                if alpha > 1e-4:
                    h_out = h_mid + rs * blk.fc2(F.gelu(blk.fc1(x2)))
                    subblock_fwds += 1.0
            del x2, mdirs, h_out_p

            if not shared_head:
                gwa, gba = ef_m.T @ feat_m.float(), ef_m.sum(dim=0)
                aux_mw[s] = b1 * aux_mw[s] + (1 - b1) * gwa
                aux_vw[s] = b2 * aux_vw[s] + (1 - b2) * (gwa * gwa)
                aux_mb[s] = b1 * aux_mb[s] + (1 - b1) * gba
                aux_vb[s] = b2 * aux_vb[s] + (1 - b2) * (gba * gba)
                aux_w[s] = aux_w[s] * (1.0 - lr_head * wd) - lr_head * (aux_mw[s] / bc1) / (
                    torch.sqrt(aux_vw[s] / bc2) + eps
                )
                aux_b[s] = aux_b[s] - lr_head * (aux_mb[s] / bc1) / (torch.sqrt(aux_vb[s] / bc2) + eps)

            h = h_out
            if s == 0 or s == L - 1:
                mem.sample()

        # 2) Final readout head update
        hf = model.ln_f(h)
        hf_f = hf.mean(dim=1).float() if model.domain == "vision" else hf.reshape(-1, d).float()
        ef, _ = loc_err(hf_f @ model.head.weight.float().T + model.head.bias.float(), yf, B_sz, T)
        gw, gb = ef.T @ hf_f, ef.sum(dim=0)
        hm_w = b1 * hm_w + (1 - b1) * gw
        hv_w = b2 * hv_w + (1 - b2) * (gw * gw)
        hm_b = b1 * hm_b + (1 - b1) * gb
        hv_b = b2 * hv_b + (1 - b2) * (gb * gb)
        model.head.weight.copy_(
            (
                model.head.weight.float() * (1.0 - lr_head * wd)
                - lr_head * (hm_w / bc1) / (torch.sqrt(hv_w / bc2) + eps)
            ).to(dtype)
        )
        model.head.bias.copy_(
            (model.head.bias.float() - lr_head * (hm_b / bc1) / (torch.sqrt(hv_b / bc2) + eps)).to(dtype)
        )
        mem.sample()

    return {
        "forward_equivs": subblock_fwds / max(1, 2 * L),
        "backprop_steps": 0,
        "tr_accept_rate": tr_accept / max(1, tr_total),
    }


def train_adamw(
    model: UnifiedTransformer,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    lr: float,
    wd: float,
    mem: MemoryTracker,
) -> dict[str, Any]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_steps = len(train_batches)
    for step, (x, y) in enumerate(train_batches):
        lr_cur = lr * cosine_factor(step, n_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss, _ = compute_loss_acc(logits, y, model.domain)
        loss.backward()
        mem.sample()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        mem.sample()
    # Explicitly clear grads & optimizer so caller teardown is clean
    opt.zero_grad(set_to_none=True)
    del opt
    return {"forward_equivs": float(3 * n_steps), "backprop_steps": n_steps, "tr_accept_rate": None}


# ---------------------------------------------------------------------------
# Calibration Grids & Single-Run Harness
# ---------------------------------------------------------------------------


def calibration_grid(domain: str, scale_tag: str, method: str) -> list[dict[str, float]]:
    if method == "frozen_lh":
        return [{"lr_head": v} for v in (1e-3, 3e-3, 1e-2)]
    if method == "mezo_es":
        return [{"lr": v, "eps_zo": 1e-2} for v in (1e-4, 3e-4, 1e-3)]
    if method == "ray_es":
        return [{"eps_ray": v} for v in (3e-3, 1e-2, 3e-2)]
    if method == "dfa_es":
        lr_h = 1e-2 if (domain == "language" and scale_tag in ("1M", "10M", "100M")) else 3e-3
        if scale_tag in ("1M", "10M"):
            return [{"lr_trunk": v, "lr_head": lr_h} for v in (3e-3, 1e-2, 3e-2, 6e-2)]
        return [{"lr_trunk": v, "lr_head": lr_h} for v in (1e-3, 3e-3, 1e-2, 3e-2)]
    if method == "align_es":
        if scale_tag in ("1M", "10M"):
            return [{"lr_trunk": v, "lr_head": 3e-3} for v in (1e-2, 3e-2, 6e-2)]
        if scale_tag in ("300M", "1B"):
            return [{"lr_trunk": v, "lr_head": 3e-3} for v in (1e-3, 3e-3, 1e-2, 3e-2)]
        return [{"lr_trunk": v, "lr_head": 3e-3} for v in (3e-3, 1e-2, 3e-2)]
    if method == "adamw":
        if scale_tag in ("1M", "10M"):
            return [{"lr": v} for v in (1e-4, 3e-4, 1e-3, 3e-3)]
        return [{"lr": v} for v in (3e-5, 1e-4, 3e-4, 1e-3)]
    raise ValueError(f"Unknown method: {method}")


def run_single(
    domain: str,
    spec: ScaleSpec,
    method: str,
    seed: int,
    hparams: dict[str, float],
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    eval_batches: list[tuple[torch.Tensor, torch.Tensor]],
    train_eval_batches: list[tuple[torch.Tensor, torch.Tensor]],
    num_classes: int,
    device: torch.device,
    dtype: torch.dtype,
    split_label: str,
) -> dict[str, Any]:
    sync_and_clear(device)
    model, init_hash, n_params = init_model_paired(
        domain=domain,
        d=spec.d,
        L=spec.L,
        nhead=spec.nhead,
        num_classes=num_classes,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    mem = MemoryTracker(device)
    mem.sample()

    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    if method == "frozen_lh":
        stats = train_frozen_lh(model, train_batches, lr_head=hparams["lr_head"], wd=WEIGHT_DECAY, mem=mem)
    elif method == "mezo_es":
        stats = train_mezo_es(
            model, train_batches, lr=hparams["lr"], wd=WEIGHT_DECAY, mem=mem, seed=seed, eps_zo=hparams["eps_zo"]
        )
    elif method == "ray_es":
        stats = train_ray_es(model, train_batches, eps_ray=hparams["eps_ray"], wd=WEIGHT_DECAY, mem=mem, seed=seed)
    elif method in ("dfa_es", "align_es"):
        stats = train_local_es(
            model,
            train_batches,
            mode=method,
            lr_trunk=hparams["lr_trunk"],
            lr_head=hparams["lr_head"],
            wd=WEIGHT_DECAY,
            mem=mem,
            seed=seed,
        )
    elif method == "adamw":
        stats = train_adamw(model, train_batches, lr=hparams["lr"], wd=WEIGHT_DECAY, mem=mem)
    else:
        raise ValueError(f"Unknown method: {method}")

    if device.type == "mps":
        torch.mps.synchronize()
    wall_sec = time.perf_counter() - t0

    # Hard zero-backprop invariant check on ALL ES arms!
    zero_grad_verified = all(p.grad is None for p in model.parameters())
    if method != "adamw":
        assert zero_grad_verified, f"Non-None grad detected in ES arm {method}!"

    val_ce, val_acc = evaluate_model(model, eval_batches, domain)
    train_ce, train_acc = evaluate_model(model, train_eval_batches, domain)
    val_ppl = math.exp(min(20.0, val_ce)) if domain == "language" else None

    del model
    sync_and_clear(device)

    n_steps = len(train_batches)
    return {
        "domain": domain,
        "scale": spec.tag,
        "d": spec.d,
        "L": spec.L,
        "nhead": spec.nhead,
        "params": n_params,
        "method": method,
        "seed": seed,
        "split": split_label,
        "steps": n_steps,
        "batch_size": BATCH_SIZE,
        "seq_len": SEQ_LEN,
        "dtype": str(dtype).replace("torch.", ""),
        "init_hash": init_hash,
        "hparams": hparams,
        "val_ce": round(val_ce, 6),
        "val_acc": round(val_acc, 6),
        "val_ppl": round(val_ppl, 4) if val_ppl is not None else None,
        "train_ce": round(train_ce, 6),
        "train_acc": round(train_acc, 6),
        "gen_gap": round(val_ce - train_ce, 6),
        "wall_sec": round(wall_sec, 4),
        "ms_per_step": round(wall_sec / max(1, n_steps) * 1000.0, 2),
        "peak_alloc_gb": round(mem.peak_alloc_gb, 4),
        "peak_driver_gb": round(mem.peak_driver_gb, 4),
        "forward_equivs": round(stats["forward_equivs"], 2),
        "backprop_steps": stats["backprop_steps"],
        "tr_accept_rate": round(stats["tr_accept_rate"], 4) if stats["tr_accept_rate"] is not None else None,
        "zero_grad_verified": zero_grad_verified,
    }


def run_calibration(
    datasets: dict[str, dict[str, Any]],
    domains: tuple[str, ...],
    scales: tuple[ScaleSpec, ...],
    device: torch.device,
    dtype: torch.dtype,
    cal_path: Path,
    resume: bool = True,
) -> dict[str, Any]:
    cal_data: dict[str, Any] = {"records": [], "selected": {}}
    if resume and cal_path.exists():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))

    done_keys = {
        (r["domain"], r["scale"], r["method"], json.dumps(r["hparams"], sort_keys=True))
        for r in cal_data.get("records", [])
    }

    for domain in domains:
        ds = datasets[domain]
        num_classes = ds["num_classes"]
        for spec in scales:
            n_steps = spec.cal_steps
            tr_b = make_batches(domain, ds["train"], n_steps, BATCH_SIZE, SEQ_LEN, CAL_SEED + 1, device, dtype)
            ev_b = make_batches(domain, ds["cal_val"], EVAL_BATCHES, BATCH_SIZE, SEQ_LEN, CAL_SEED + 2, device, dtype)
            tr_ev_b = tr_b[-min(EVAL_BATCHES, len(tr_b)) :]

            for method in METHODS:
                grid = calibration_grid(domain, spec.tag, method)
                for hp in grid:
                    key = (domain, spec.tag, method, json.dumps(hp, sort_keys=True))
                    if key in done_keys:
                        continue
                    rec = run_single(
                        domain, spec, method, CAL_SEED, hp, tr_b, ev_b, tr_ev_b, num_classes, device, dtype, "cal_val"
                    )
                    cal_data["records"].append(rec)
                    done_keys.add(key)
                    print(
                        f"[CAL] {domain:8s} {spec.tag:4s} {method:10s} hp={hp} | "
                        f"val_ce={rec['val_ce']:.4f} acc={rec['val_acc']*100:5.2f}% "
                        f"gap={rec['gen_gap']:+.4f} | {rec['wall_sec']:5.1f}s | {rec['peak_alloc_gb']:.2f}GB",
                        flush=True,
                    )
                    # Save incrementally after each run
                    cal_path.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")

                # Pick best valid hparams for this (domain, scale, method)
                cands = [
                    r
                    for r in cal_data["records"]
                    if r["domain"] == domain and r["scale"] == spec.tag and r["method"] == method and math.isfinite(r["val_ce"])
                ]
                best = min(cands, key=lambda r: r["val_ce"])
                cal_data["selected"][f"{domain}:{spec.tag}:{method}"] = {
                    "hparams": best["hparams"],
                    "cal_val_ce": best["val_ce"],
                    "cal_val_acc": best["val_acc"],
                    "cal_steps": best["steps"],
                }
                cal_path.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")

            del tr_b, ev_b, tr_ev_b
            sync_and_clear(device)

    return cal_data


def run_evaluation(
    datasets: dict[str, dict[str, Any]],
    cal_data: dict[str, Any],
    domains: tuple[str, ...],
    scales: tuple[ScaleSpec, ...],
    device: torch.device,
    dtype: torch.dtype,
    jsonl_path: Path,
    json_path: Path,
    resume: bool = True,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    done_keys = {(r["domain"], r["scale"], r["seed"], r["method"]) for r in records}

    for domain in domains:
        ds = datasets[domain]
        num_classes = ds["num_classes"]
        for spec in scales:
            for seed in spec.holdout_seeds:
                tr_b = make_batches(domain, ds["train"], MAIN_STEPS, BATCH_SIZE, SEQ_LEN, seed * 100 + 1, device, dtype)
                ev_b = make_batches(
                    domain, ds["test_val"], EVAL_BATCHES, BATCH_SIZE, SEQ_LEN, seed * 100 + 2, device, dtype
                )
                tr_ev_b = tr_b[-EVAL_BATCHES:]

                init_hashes: dict[str, str] = {}
                for method in METHODS:
                    key = (domain, spec.tag, seed, method)
                    if key in done_keys:
                        existing = next(
                            r
                            for r in records
                            if r["domain"] == domain and r["scale"] == spec.tag and r["seed"] == seed and r["method"] == method
                        )
                        init_hashes[method] = existing["init_hash"]
                        continue
                    sel_key = f"{domain}:{spec.tag}:{method}"
                    hp = cal_data["selected"][sel_key]["hparams"]
                    rec = run_single(
                        domain, spec, method, seed, hp, tr_b, ev_b, tr_ev_b, num_classes, device, dtype, "test_val"
                    )
                    init_hashes[method] = rec["init_hash"]
                    records.append(rec)
                    done_keys.add(key)
                    with jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    ppl_str = f" ppl={rec['val_ppl']:6.2f}" if rec["val_ppl"] is not None else ""
                    print(
                        f"[EVAL] {domain:8s} {spec.tag:4s} s={seed} {method:10s} | "
                        f"val_ce={rec['val_ce']:.4f}{ppl_str} acc={rec['val_acc']*100:5.2f}% "
                        f"gap={rec['gen_gap']:+.4f} | {rec['wall_sec']:5.1f}s | "
                        f"alloc={rec['peak_alloc_gb']:.2f}GB drv={rec['peak_driver_gb']:.2f}GB",
                        flush=True,
                    )

                # Assert strict paired init_hash across all 6 arms
                uniq_hashes = set(init_hashes.values())
                assert len(uniq_hashes) == 1, f"Paired init_hash mismatch on {domain}/{spec.tag}/s={seed}: {init_hashes}"

                del tr_b, ev_b, tr_ev_b
                sync_and_clear(device)

    payload = {
        "protocol": "experiments/scale1b-plan.md",
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "batch_size": BATCH_SIZE,
        "seq_len": SEQ_LEN,
        "main_steps": MAIN_STEPS,
        "eval_batches": EVAL_BATCHES,
        "weight_decay": WEIGHT_DECAY,
        "datasets": {
            "language": {"path": str(DEFAULT_SHAKESPEARE), "sha256": datasets["language"]["sha256"]},
            "vision": {"path": str(DEFAULT_CIFAR10), "sha256": datasets["vision"]["sha256"]},
        },
        "calibration": cal_data["selected"],
        "records": records,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="1M -> 1B Language & Vision ES vs Backprop scaling study")
    parser.add_argument("--mode", choices=("calibrate", "eval", "both"), default="both")
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--scales", nargs="+", choices=list(SCALE_BY_TAG.keys()), default=list(SCALE_BY_TAG.keys()))
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device, dtype = get_device_dtype(force_cpu=args.cpu)
    print(f"Running scale1b on device={device}, dtype={dtype}", flush=True)

    datasets = {
        "language": load_shakespeare(),
        "vision": load_cifar10(),
    }
    selected_domains = tuple(args.domains)
    selected_scales = tuple(SCALE_BY_TAG[s] for s in args.scales)
    cal_path = RESULTS_DIR / "scale1b_calibration.json"
    jsonl_path = RESULTS_DIR / "scale1b.jsonl"
    json_path = RESULTS_DIR / "scale1b.json"

    if args.mode in ("calibrate", "both"):
        cal_data = run_calibration(
            datasets, selected_domains, selected_scales, device, dtype, cal_path, resume=not args.no_resume
        )
    else:
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))

    if args.mode in ("eval", "both"):
        run_evaluation(
            datasets, cal_data, selected_domains, selected_scales, device, dtype, jsonl_path, json_path, resume=not args.no_resume
        )


if __name__ == "__main__":
    main()
