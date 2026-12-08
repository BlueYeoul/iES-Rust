"""Compare against a pinned state-spaces/mamba checkout, without CUDA or monkeypatching Torch."""

import argparse
import ast
import json
import math
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import torch
from einops import rearrange, repeat
from ies_rust import nn as ies
from torch import nn
from torch.nn import functional as F

REV = "e9594ce1c732d97440f0332fdc43170a2294dbfa"


def upstream(root):
    """Load only named definitions from pinned git blobs. Skip GPU imports and test runners."""
    env = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": math,
        "rearrange": rearrange,
        "repeat": repeat,
        "Optional": Optional,
        "Tuple": Tuple,
        "PyTorchModelHubMixin": type("HubMixin", (), {}),
        "selective_state_update": None,
        "causal_conv1d_update": None,
    }

    def load(path, *names):
        source = subprocess.check_output(
            ["git", "-C", str(root), "show", f"{REV}:{path}"]
        )
        tree = ast.parse(source, filename=path)
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        ]
        assert len(tree.body) == len(names)
        exec(compile(tree, path, "exec"), env)

    load("mamba_ssm/ops/triton/layernorm_gated.py", "RMSNorm", "rms_norm_ref")
    env["RMSNormGated"] = env["RMSNorm"]
    env["rmsnorm_fn"] = env["rms_norm_ref"]
    load("mamba_ssm/modules/mamba_simple.py", "Mamba")
    load("mamba_ssm/modules/mamba2.py", "Mamba2")
    load("mamba_ssm/modules/mamba3.py", "Mamba3", "heavy_tail_activation")
    load("tests/ops/triton/test_mamba3_siso.py", "mamba3_siso_step_ref")
    load("tests/ops/tilelang/test_mamba3_mimo.py", "mamba3_MIMO_step_ref")
    cache = []

    def siso(**kw):
        args = {
            k: kw[k]
            for k in (
                "Q",
                "K",
                "V",
                "ADT",
                "DT",
                "Trap",
                "Q_bias",
                "K_bias",
                "Angles",
                "D",
                "Z",
            )
        }
        y, (theta, s, k, v) = env["mamba3_siso_step_ref"](**args)
        cache[:] = [theta, s, k.unsqueeze(2), v.unsqueeze(2)]
        return y

    def mimo(**kw):
        args = {
            k: kw[k]
            for k in (
                "Q",
                "K",
                "V",
                "ADT",
                "DT",
                "Trap",
                "Q_bias",
                "K_bias",
                "Angles",
                "D",
                "Z",
                "MIMO_V",
                "MIMO_Z",
            )
        }
        weight = kw["outproj_norm_weight"]
        y, end = env["mamba3_MIMO_step_ref"](
            **args,
            MIMO_O=kw["MIMO_Out"],
            fused_norm=kw["fuse_pregate_headwise_rms_norm"],
            outproj_norm_weight=weight.view(kw["V"].shape[-2:])
            if weight is not None
            else None,
            outproj_norm_eps=kw["outproj_norm_eps"],
        )
        cache[:] = end
        return y

    env["mamba3_siso_combined"] = siso
    env["mamba3_mimo_combined"] = mimo
    return env, cache


def compare(a, b, atol, rtol=0):
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    return (a - b).abs().max().item()


CASES = [
    ("Mamba", {}),
    (
        "Mamba",
        {
            "dt_rank": 3,
            "dt_init": "constant",
            "bias": True,
            "conv_bias": False,
            "d_conv": 2,
        },
    ),
    ("Mamba2", {"headdim": 4}),
    (
        "Mamba2",
        {"headdim": 8, "norm_before_gate": True, "bias": True, "conv_init": 0.2},
    ),
    ("Mamba2", {"headdim": 4, "rmsnorm": False, "conv_bias": False}),
    ("Mamba3", {"headdim": 4}),
    (
        "Mamba3",
        {"headdim": 4, "rope_fraction": 1.0, "ngroups": 2, "is_outproj_norm": True},
    ),
    ("Mamba3", {"headdim": 4, "is_mimo": True, "mimo_rank": 3, "ngroups": 2}),
    (
        "Mamba3",
        {
            "headdim": 4,
            "is_mimo": True,
            "mimo_rank": 2,
            "is_outproj_norm": True,
            "rope_fraction": 1.0,
        },
    ),
]


@torch.no_grad()
def verify(root):
    env, cache = upstream(root)
    torch.set_num_threads(1)
    rows = []
    configs = [(name, {"d_model": 16, "d_state": 8, **opts}) for name, opts in CASES]
    configs.extend((name, {"d_model": 64}) for name in ("Mamba", "Mamba2", "Mamba3"))
    configs.append(("Mamba3", {"d_model": 64, "is_mimo": True}))
    for name, cfg in configs:
        diffs = {"init": 0.0, "output": 0.0, "cache": 0.0, "split": 0.0}
        exceedances = []
        for seed in (10, 23, 91):
            torch.manual_seed(seed)
            ref = env[name](**cfg).eval()
            torch.manual_seed(seed)
            model = getattr(ies, name)(**cfg).eval()
            assert ref.state_dict().keys() == model.state_dict().keys()
            for key, w in ref.state_dict().items():
                diffs["init"] = max(
                    diffs["init"], compare(model.state_dict()[key], w, 1.5e-6)
                )
            # Nonuniform gates, D and biases catch layout bugs hidden by constants.
            if seed == 91:
                for p in ref.parameters():
                    p.add_(0.07 * torch.randn_like(p))
            model.load_state_dict(ref.state_dict(), strict=True)
            x = torch.randn(2, 67, cfg["d_model"])
            if name == "Mamba3":
                expected = ref(x)
                states = tuple(cache)
            else:
                states = ref.allocate_inference_cache(2, x.shape[1])
                expected = torch.cat(
                    [ref.step(u, *states)[0] for u in x.split(1, dim=1)], dim=1
                )
            actual, end = model(x, return_state=True)
            # Preserve the initial absolute-only diagnostic. Large Mamba-3
            # readouts also need a scale-aware float32 comparison.
            err = (actual - expected).abs()
            over = err > 2e-5
            if over.any():
                exceedances.append(
                    {
                        "seed": seed,
                        "count": over.sum().item(),
                        "total": actual.numel(),
                        "reference_at_max_abs": expected.flatten()[err.argmax()].item(),
                        "max_relative_over_threshold": (
                            err[over] / expected[over].abs()
                        )
                        .max()
                        .item(),
                    }
                )
            diffs["output"] = max(
                diffs["output"], compare(actual, expected, 2e-5, 5e-6)
            )
            for a, b in zip(end, states, strict=True):
                diffs["cache"] = max(diffs["cache"], compare(a, b, 3e-5))
            left, mid = model(x[:, :17], return_state=True)
            right, final = model(x[:, 17:], mid, return_state=True)
            diffs["split"] = max(
                diffs["split"], compare(torch.cat([left, right], 1), actual, 2e-5)
            )
            for a, b in zip(end, final, strict=True):
                diffs["split"] = max(diffs["split"], compare(a, b, 2e-5))
        rows.append(
            {
                "name": name,
                "options": cfg,
                "max_abs_error": diffs,
                "outputs_above_abs_2e-5": exceedances,
            }
        )
    return {
        "source": f"https://github.com/state-spaces/mamba/tree/{REV}",
        "torch": str(torch.__version__),
        "device": "cpu",
        "dtype": "float32",
        "seeds": [10, 23, 91],
        "batch": 2,
        "length": 67,
        "output_atol": 2e-5,
        "output_rtol": 5e-6,
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path("target/reference/mamba"))
    args = parser.parse_args()
    print(json.dumps(verify(args.checkout), indent=2, allow_nan=False))
