"""Dense attention, encoder and decoder using Rust forward operators."""

from copy import deepcopy

import torch
from torch import nn

from ._layers import GELU, Dropout, LayerNorm, Linear, ReLU, _Frozen, _linear, _run


def _mask(x, shapes, dtype):
    if x is None:
        return None
    if tuple(x.shape) not in shapes:
        raise ValueError("invalid attention mask shape")
    if x.dtype == torch.bool:
        return torch.zeros_like(x, dtype=dtype).masked_fill_(x, -torch.inf)
    if not x.is_floating_point():
        raise TypeError("expected boolean or additive floating mask")
    return x


class MultiheadAttention(_Frozen, nn.MultiheadAttention):
    @torch.no_grad()
    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        if self.bias_k is not None or self.add_zero_attn:
            raise NotImplementedError("extra attention tokens are unsupported")
        single = query.ndim == 2
        if (
            query.ndim not in (2, 3)
            or key.ndim != query.ndim
            or value.ndim != query.ndim
        ):
            raise ValueError("expected dense queries, keys and values")
        q, k, v = [
            x.unsqueeze(0) if single else x if self.batch_first else x.transpose(0, 1)
            for x in (query, key, value)
        ]
        b, t, d = q.shape
        h = self.num_heads
        s = k.shape[1]
        if k.shape[:2] != v.shape[:2] or b != k.shape[0] or d != self.embed_dim:
            raise ValueError("attention shape mismatch")
        w = (
            self.in_proj_weight.chunk(3)
            if self.in_proj_weight is not None
            else (self.q_proj_weight, self.k_proj_weight, self.v_proj_weight)
        )
        bias = (
            self.in_proj_bias.chunk(3) if self.in_proj_bias is not None else (None,) * 3
        )
        q, k, v = [_linear(x, a, c) for x, a, c in zip((q, k, v), w, bias, strict=True)]
        mask = _mask(attn_mask, [(t, s), (b * h, t, s)], q.dtype)
        pad = _mask(key_padding_mask, [(s,)] if single else [(b, s)], q.dtype)
        drop = (
            Dropout(self.dropout)(q.new_ones(b, h, t, s))
            if self.training and self.dropout
            else None
        )
        y, *weights = _run(
            "attention",
            [b, t, s, d, h, int(is_causal), int(need_weights)],
            q,
            k,
            v,
            mask,
            pad,
            drop,
        )
        out = _linear(y.view(b, t, d), self.out_proj.weight, self.out_proj.bias)
        output = (
            out.squeeze(0)
            if single
            else out
            if self.batch_first
            else out.transpose(0, 1)
        )
        if not need_weights:
            return output, None
        a = weights[0].view(b, h, t, s)
        if average_attn_weights:
            a = a.mean(1)
        return output, a.squeeze(0) if single else a


def _add(x, y):
    if x.shape != y.shape:
        raise ValueError("residual shape mismatch")
    return _run("add", [], x, y)[0].reshape_as(x)


class _Layer(nn.Module):
    decoder = False

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        layer_norm_eps=1e-5,
        batch_first=False,
        norm_first=False,
        bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory = {"device": device, "dtype": dtype, "bias": bias}
        self.self_attn = MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first, **factory
        )
        if self.decoder:
            self.multihead_attn = MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=batch_first, **factory
            )
        self.linear1 = Linear(d_model, dim_feedforward, **factory)
        self.linear2 = Linear(dim_feedforward, d_model, **factory)
        self.norm_first = norm_first
        self.dropout = Dropout(dropout)
        if activation not in ("relu", "gelu"):
            raise ValueError("use 'relu' or 'gelu'")
        self.activation = GELU() if activation == "gelu" else ReLU()
        for i in range(1, 4 if self.decoder else 3):
            setattr(self, f"norm{i}", LayerNorm(d_model, eps=layer_norm_eps, **factory))
            setattr(self, f"dropout{i}", Dropout(dropout))

    def _block(self, x, i, fn):
        norm = getattr(self, f"norm{i}")
        drop = getattr(self, f"dropout{i}")
        y = _add(x, drop(fn(norm(x) if self.norm_first else x)))
        return y if self.norm_first else norm(y)

    def _ff(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerEncoderLayer(_Layer):
    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        x = self._block(
            src,
            1,
            lambda q: self.self_attn(
                q, q, q, src_key_padding_mask, False, src_mask, is_causal=is_causal
            )[0],
        )
        return self._block(x, 2, self._ff)


class TransformerDecoderLayer(_Layer):
    decoder = True

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        tgt_is_causal=False,
        memory_is_causal=False,
    ):
        x = self._block(
            tgt,
            1,
            lambda q: self.self_attn(
                q, q, q, tgt_key_padding_mask, False, tgt_mask, is_causal=tgt_is_causal
            )[0],
        )
        x = self._block(
            x,
            2,
            lambda q: self.multihead_attn(
                q,
                memory,
                memory,
                memory_key_padding_mask,
                False,
                memory_mask,
                is_causal=memory_is_causal,
            )[0],
        )
        return self._block(x, 3, self._ff)


class _Stack(nn.Module):
    def __init__(self, layer, num_layers, norm=None):
        super().__init__()
        if num_layers < 1:
            raise ValueError("expected a positive layer count")
        self.layers = nn.ModuleList(deepcopy(layer) for _ in range(num_layers))
        self.num_layers = num_layers
        self.norm = norm

    def _apply_layers(self, x, *args):
        for layer in self.layers:
            x = layer(x, *args)
        return self.norm(x) if self.norm is not None else x


class TransformerEncoder(_Stack):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__(encoder_layer, num_layers, norm)

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=False):
        return self._apply_layers(src, mask, src_key_padding_mask, is_causal)


class TransformerDecoder(_Stack):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__(decoder_layer, num_layers, norm)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        tgt_is_causal=False,
        memory_is_causal=False,
    ):
        return self._apply_layers(
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            tgt_is_causal,
            memory_is_causal,
        )


class Transformer(nn.Module):
    generate_square_subsequent_mask = staticmethod(
        nn.Transformer.generate_square_subsequent_mask
    )

    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        *,
        layer_norm_eps=1e-5,
        batch_first=False,
        norm_first=False,
        bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model, self.nhead, self.batch_first = d_model, nhead, batch_first
        args = (
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            layer_norm_eps,
            batch_first,
            norm_first,
            bias,
            device,
            dtype,
        )

        def norm():
            return LayerNorm(
                d_model, eps=layer_norm_eps, bias=bias, device=device, dtype=dtype
            )

        self.encoder = TransformerEncoder(
            TransformerEncoderLayer(*args), num_encoder_layers, norm()
        )
        self.decoder = TransformerDecoder(
            TransformerDecoderLayer(*args), num_decoder_layers, norm()
        )
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        src,
        tgt,
        src_mask=None,
        tgt_mask=None,
        memory_mask=None,
        src_key_padding_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        src_is_causal=False,
        tgt_is_causal=False,
        memory_is_causal=False,
    ):
        memory = self.encoder(src, src_mask, src_key_padding_mask, src_is_causal)
        return self.decoder(
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            tgt_is_causal,
            memory_is_causal,
        )
