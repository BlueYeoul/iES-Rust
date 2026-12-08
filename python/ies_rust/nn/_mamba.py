"""Mamba mixers with the parameter layout of state-spaces/mamba."""

import math

import torch
from torch import nn

from ._layers import Linear, RMSNorm, _run


def _parameter(x):
    return nn.Parameter(x, requires_grad=False)


def _dt(count, low, high, floor, dtype):
    u = torch.rand(count, dtype=dtype)
    return _parameter(_run("dt_init", [], u, options=[low, high, floor])[0])


class _Mixer(nn.Module):
    def __init__(self, d_model, d_state, expand, headdim, groups, device, dtype):
        super().__init__()
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError("Mamba requires CPU storage")
        if dtype not in (None, torch.float32, torch.float64):
            raise TypeError("expected float32 or float64")
        if any(
            not isinstance(n, int) or n < 1
            for n in (d_model, d_state, expand, headdim, groups)
        ):
            raise ValueError("expected positive integer dimensions")
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = d_model * expand
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        self.ngroups = groups
        if self.d_inner % headdim or self.nheads % groups:
            raise ValueError(
                "headdim must divide d_inner and ngroups must divide nheads"
            )

    def initial_state(self, batch_size):
        return tuple(
            self.in_proj.weight.new_zeros(batch_size, *shape) for shape in self._shapes
        )

    @torch.no_grad()
    def forward(self, x, state=None, *, return_state=False):
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("expected [batch, time, d_model]")
        b, t, _ = x.shape
        if state is None:
            state = self.initial_state(b)
        if (
            not isinstance(state, (list, tuple))
            or len(state) != len(self._shapes)
            or any(a.shape != (b, *s) for a, s in zip(state, self._shapes, strict=True))
        ):
            raise ValueError("invalid Mamba state")
        y, *end = self._scan(self.in_proj(x), state)
        out = self.out_proj(y.view(b, t, self.d_inner))
        if return_state:
            return out, tuple(
                a.view(b, *s) for a, s in zip(end, self._shapes, strict=True)
            )
        return out

    def step(self, x, state=None):
        """Consume [batch, width] and return (output, new_state) without mutating state."""
        if x.ndim != 2:
            raise ValueError("expected [batch, d_model] for step")
        y, state = self(x.unsqueeze(1), state, return_state=True)
        return y.squeeze(1), state


class _ConvMixer(_Mixer):
    def _conv(self, channels, k, conv_bias, dtype):
        if k < 1:
            raise ValueError("d_conv must be positive")
        self.d_conv = k
        # Parameter container only. Rust updates the depthwise convolution cache.
        self.conv1d = nn.Conv1d(
            channels,
            channels,
            k,
            padding=k - 1,
            groups=channels,
            bias=conv_bias,
            dtype=dtype,
        )
        self._shapes = (
            (channels, k),
            (self.d_inner, self.d_state)
            if self.version == 1
            else (self.nheads, self.headdim, self.d_state),
        )

    def _scan(self, x, state):
        first = self.version == 1
        dims = [
            *x.shape[:2],
            self.d_inner,
            self.d_state,
            self.d_conv,
            self.headdim,
            self.ngroups,
            self.dt_rank if first else 0,
            int(not first and self.norm_before_gate),
        ]
        return _run(
            "mamba" if first else "mamba2",
            dims,
            x,
            self.conv1d.weight,
            self.conv1d.bias,
            self.x_proj.weight if first else None,
            self.dt_proj.weight if first else None,
            self.dt_proj.bias if first else self.dt_bias,
            self.A_log,
            self.D,
            self.norm.weight if not first and self.rmsnorm else None,
            *state,
        )


class Mamba(_ConvMixer):
    """Mamba-1 selective scan with S4D-Real initialization."""

    version = 1

    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        *,
        device=None,
        dtype=None,
    ):
        super().__init__(d_model, d_state, expand, 1, 1, device, dtype)
        d = self.d_inner
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        if (
            not isinstance(self.dt_rank, int)
            or self.dt_rank <= 0
            or not math.isfinite(dt_scale)
            or dt_scale < 0
        ):
            raise ValueError("invalid dt_rank or dt_scale")
        self.in_proj = Linear(d_model, 2 * d, bias=bias, dtype=dtype)
        self._conv(d, d_conv, conv_bias, dtype)
        self.x_proj = Linear(d, self.dt_rank + 2 * d_state, bias=False, dtype=dtype)
        self.dt_proj = Linear(self.dt_rank, d, dtype=dtype)
        bound = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, bound)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -bound, bound)
        else:
            raise ValueError("dt_init must be 'random' or 'constant'")
        self.dt_proj.bias = _dt(d, dt_min, dt_max, dt_init_floor, dtype)
        self.dt_proj.bias._no_reinit = True
        self.A_log = _parameter(
            torch.arange(1, d_state + 1, dtype=torch.float32).log().repeat(d, 1)
        )
        self.D = _parameter(torch.ones(d))
        self.out_proj = Linear(d, d_model, bias=bias, dtype=dtype)
        self.requires_grad_(False)


Mamba1 = Mamba


class Mamba2(_ConvMixer):
    """Full-width Mamba-2 SSD recurrence with grouped B/C and gated RMSNorm."""

    version = 2

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        *,
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        bias=False,
        conv_bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__(d_model, d_state, expand, headdim, ngroups, device, dtype)
        d, h = self.d_inner, self.nheads
        self.d_ssm = d
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.D_has_hdim = D_has_hdim
        channels = d + 2 * ngroups * d_state
        self.in_proj = Linear(d_model, d + channels + h, bias=bias, dtype=dtype)
        self._conv(channels, d_conv, conv_bias, dtype)
        if conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -conv_init, conv_init)
        self.dt_bias = _dt(h, dt_min, dt_max, dt_init_floor, dtype)
        lo, hi = A_init_range
        if not 0 < lo <= hi or not math.isfinite(hi):
            raise ValueError("invalid A_init_range")
        self.A_log = _parameter(
            torch.empty(h, dtype=torch.float32).uniform_(lo, hi).log().to(dtype=dtype)
        )
        self.D = _parameter(torch.ones(d if D_has_hdim else h))
        if rmsnorm:
            self.norm = RMSNorm(d, eps=1e-5, dtype=dtype)
        self.out_proj = Linear(d, d_model, bias=bias, dtype=dtype)
        self.requires_grad_(False)


class Mamba3(_Mixer):
    """Exponential-trapezoidal mixer with partial rotary state and SISO/MIMO."""

    def __init__(
        self,
        d_model,
        d_state=128,
        expand=2,
        headdim=64,
        ngroups=1,
        rope_fraction=0.5,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        A_floor=1e-4,
        is_outproj_norm=False,
        is_mimo=False,
        mimo_rank=4,
        *,
        device=None,
        dtype=None,
    ):
        super().__init__(d_model, d_state, expand, headdim, ngroups, device, dtype)
        self.A_floor = A_floor
        self.is_mimo = is_mimo
        self.is_outproj_norm = is_outproj_norm
        self.mimo_rank = r = mimo_rank if is_mimo else 1
        self.num_bc_heads = ngroups
        self.num_rope_angles = a = int(d_state * rope_fraction) // 2
        if (
            rope_fraction not in (0.5, 1.0)
            or a < 1
            or d_state % 2
            or r < 1
            or A_floor < 0
            or not math.isfinite(A_floor)
        ):
            raise ValueError("invalid rotary fraction, state width, rank or A_floor")
        d, h, n = self.d_inner, self.nheads, d_state
        self.in_proj = Linear(
            d_model, 2 * d + 2 * n * ngroups * r + 3 * h + a, bias=False, dtype=dtype
        )
        self.dt_bias = _dt(h, dt_min, dt_max, dt_init_floor, torch.float32)
        self.B_bias = _parameter(torch.ones(h, r, n, dtype=torch.float32))
        self.C_bias = _parameter(torch.ones(h, r, n, dtype=torch.float32))
        self.B_norm = RMSNorm(n, eps=1e-5, dtype=dtype)
        self.C_norm = RMSNorm(n, eps=1e-5, dtype=dtype)
        if is_mimo:
            self.mimo_x = _parameter(torch.full((h, r, headdim), 1.0 / r))
            self.mimo_z = _parameter(torch.ones(h, r, headdim))
            self.mimo_o = _parameter(torch.full((h, r, headdim), 1.0 / r))
        self.D = _parameter(torch.ones(h))
        if is_outproj_norm:
            self.norm = RMSNorm(d, eps=1e-5, dtype=dtype)
        self.out_proj = Linear(d, d_model, bias=False, dtype=dtype)
        self._shapes = ((h, a), (h, headdim, n), (h, r, n), (h, r, headdim))
        self.requires_grad_(False)

    def _scan(self, x, state):
        dims = [
            *x.shape[:2],
            self.d_inner,
            self.d_state,
            self.headdim,
            self.ngroups,
            self.mimo_rank,
            self.num_rope_angles,
            int(self.is_mimo),
        ]
        mimo = [getattr(self, "mimo_" + k, None) for k in "xzo"]
        return _run(
            "mamba3",
            dims,
            x,
            self.dt_bias,
            self.B_bias,
            self.C_bias,
            self.B_norm.weight,
            self.C_norm.weight,
            self.D,
            *mimo,
            self.norm.weight if self.is_outproj_norm else None,
            *state,
            options=[self.A_floor],
        )
