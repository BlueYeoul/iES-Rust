"""Tensor storage, initialization and registration come from Torch. Rust runs the math."""

from math import prod

import torch
from torch import nn
from torch.nn.modules.utils import _pair

from .._native import nn_run


def _check(x):
    if x.device.type != "cpu" or x.dtype not in (torch.float32, torch.float64):
        raise TypeError("expected a CPU float32 or float64 tensor")
    if not x.numel():
        raise ValueError("empty tensors are unsupported")


def _run(op, dims, *args, options=(), dtype=None):
    buffers = []
    for x in args:
        if x is None:
            buffers.append(b"")
            continue
        _check(x)
        buffers.append(x.detach().resolve_neg().double().contiguous().numpy().tobytes())
    result = nn_run(op, list(dims), buffers, list(options))
    return tuple(
        torch.frombuffer(bytearray(buf), dtype=torch.float64).to(
            dtype=dtype or args[0].dtype
        )
        for buf in result
    )


class _Frozen:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requires_grad_(False)


def _linear(x, weight, bias):
    out, features = weight.shape
    if x.ndim < 1 or x.shape[-1] != features or features == 0:
        raise ValueError("linear input width mismatch")
    (y,) = _run("linear", (x.numel() // features, features, out), x, weight, bias)
    return y.reshape(*x.shape[:-1], out)


class Linear(_Frozen, nn.Linear):
    def forward(self, input):
        return _linear(input, self.weight, self.bias)


class Embedding(_Frozen, nn.Embedding):
    def forward(self, input):
        if self.max_norm is not None:
            raise NotImplementedError("embedding max_norm mutates weights")
        if input.dtype not in (torch.int32, torch.int64):
            raise TypeError("expected integer indices")
        (y,) = _run(
            "embedding",
            self.weight.shape,
            input.double(),
            self.weight,
            dtype=self.weight.dtype,
        )
        return y.reshape(*input.shape, self.embedding_dim)


def _spatial(layer, x, pool=False):
    if x.ndim not in (3, 4):
        raise ValueError("expected CHW or NCHW")
    c, h, w = x.shape[-3:]
    batch = x.shape[0] if x.ndim == 4 else 1
    kh, kw = _pair(layer.kernel_size)
    sh, sw = _pair(layer.stride)
    ph, pw = _pair(layer.padding)
    dh, dw = _pair(layer.dilation)
    out, groups, weight, bias = (
        (c, c, None, None)
        if pool
        else (layer.out_channels, layer.groups, layer.weight, layer.bias)
    )
    if not pool and c != layer.in_channels:
        raise ValueError("wrong input channels")
    dims = batch, c, h, w, out, kh, kw, sh, sw, ph, pw, dh, dw, groups
    (y,) = _run("maxpool2d" if pool else "conv2d", dims, x, weight, bias)
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return y.reshape(*x.shape[:-3], out, oh, ow)


class Conv2d(_Frozen, nn.Conv2d):
    def forward(self, input):
        if self.padding_mode != "zeros" or isinstance(self.padding, str):
            raise NotImplementedError("use numeric zero padding")
        return _spatial(self, input)


class MaxPool2d(nn.MaxPool2d):
    def forward(self, input):
        if self.ceil_mode or self.return_indices:
            raise NotImplementedError(
                "only floor-mode pooling without indices is supported"
            )
        return _spatial(self, input, True)


class _Activation(nn.Module):
    def forward(self, input):
        return _run(type(self).__name__.lower(), (), input)[0].reshape_as(input)


class ReLU(_Activation):
    pass


class SiLU(_Activation):
    pass


class Tanh(_Activation):
    pass


class GELU(_Activation):
    pass


class Dropout(nn.Dropout):
    def forward(self, input):
        if self.inplace:
            raise NotImplementedError("in-place dropout is unsupported")
        if not self.training or self.p == 0:
            return input.detach()
        seed = torch.randint(1 << 26, (2,)).tolist()
        return _run("dropout", seed, input, options=[self.p])[0].reshape_as(input)


def _normalize(op, layer, x):
    if x.shape[-len(layer.normalized_shape) :] != layer.normalized_shape:
        raise ValueError("normalization shape mismatch")
    eps = layer.eps if layer.eps is not None else torch.finfo(x.dtype).eps
    (y,) = _run(
        op,
        [prod(layer.normalized_shape)],
        x,
        layer.weight,
        getattr(layer, "bias", None),
        options=[eps],
    )
    return y.reshape_as(x)


class LayerNorm(_Frozen, nn.LayerNorm):
    def forward(self, input):
        return _normalize("layer_norm", self, input)


class RMSNorm(_Frozen, nn.RMSNorm):
    def forward(self, input):
        return _normalize("rms_norm", self, input)


class _Recurrent(_Frozen):
    @torch.no_grad()
    def forward(self, input, hx=None):
        if (
            not isinstance(input, torch.Tensor)
            or input.ndim not in (2, 3)
            or input.shape[-1] != self.input_size
        ):
            raise ValueError("expected a dense recurrent input ending in input_size")
        if getattr(self, "proj_size", 0):
            raise NotImplementedError("LSTM projection is unsupported")
        single = input.ndim == 2
        x = (
            input.unsqueeze(0)
            if single
            else input
            if self.batch_first
            else input.transpose(0, 1)
        )
        b, t, _ = x.shape
        h = self.hidden_size
        directions = 2 if self.bidirectional else 1
        layers = self.num_layers * directions
        lstm = self.mode == "LSTM"
        count = 2 if lstm else 1
        if hx is None:
            initial = [x.new_zeros(layers, b, h) for _ in range(count)]
        else:
            initial = hx if lstm else (hx,)
            expected = (layers, h) if single else (layers, b, h)
            if (
                not isinstance(initial, (tuple, list))
                or len(initial) != count
                or any(z.shape != expected for z in initial)
            ):
                raise ValueError("invalid recurrent initial state")
            initial = [z.reshape(layers, b, h) for z in initial]
        last, cell = [], []
        for layer in range(self.num_layers):
            outputs = []
            for reverse in range(directions):
                suffix = f"_l{layer}" + ("_reverse" if reverse else "")
                weights = [
                    getattr(self, name + suffix, None)
                    for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
                ]
                idx = layer * directions + reverse
                y, hn, *cn = _run(
                    self.mode.lower(),
                    [b, t, x.shape[-1], h, reverse],
                    x,
                    *weights,
                    initial[0][idx],
                    initial[1][idx] if lstm else None,
                )
                outputs.append(y.view(b, t, h))
                last.append(hn.view(b, h))
                if lstm:
                    cell.append(cn[0].view(b, h))
            x = torch.cat(outputs, dim=-1) if directions == 2 else outputs[0]
            if self.dropout and self.training and layer + 1 < self.num_layers:
                x = Dropout(self.dropout)(x)

        def stack(states):
            v = torch.stack(states)
            return v.squeeze(1) if single else v

        out = x.squeeze(0) if single else x if self.batch_first else x.transpose(0, 1)
        return out, (stack(last), stack(cell)) if lstm else stack(last)


class RNN(_Recurrent, nn.RNN):
    pass


class GRU(_Recurrent, nn.GRU):
    pass


class LSTM(_Recurrent, nn.LSTM):
    pass


class _Loss(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("unknown loss reduction")
        self.reduction = reduction

    def _reduce(self, values, shape, dtype):
        if self.reduction == "none":
            return values.view(shape).to(dtype)
        (result,) = _run("reduce", [int(self.reduction == "mean")], values, dtype=dtype)
        return result[0]


class CrossEntropyLoss(_Loss):
    """Class-index targets. Channel dimension is 1 for batched logits."""

    def forward(self, input, target):
        if target.dtype not in (torch.int32, torch.int64) or input.ndim < 1:
            raise TypeError("expected logits and integer class indices")
        x = input.movedim(1, -1) if input.ndim > 1 else input
        if target.shape != x.shape[:-1]:
            raise ValueError("class target shape mismatch")
        (values,) = _run(
            "cross_entropy", [x.shape[-1]], x, target.double(), dtype=torch.float64
        )
        return self._reduce(values, target.shape, input.dtype)


class MSELoss(_Loss):
    def forward(self, input, target):
        if input.shape != target.shape:
            raise ValueError("expected equal shapes")
        (values,) = _run("mse", [], input, target, dtype=torch.float64)
        return self._reduce(values, target.shape, input.dtype)
