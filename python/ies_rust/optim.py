"""Derivative-free optimizers for registered CPU parameters."""

import torch

from ._native import RealSearch


class ES:
    """Mirrored (1+2) minimization. Use a side-effect-free loss closure on a fixed batch.

    Recreate after externally replacing weights. The Rust search retains a float64
    parent even for float32 models. Each candidate sees the same Torch CPU RNG state.
    """

    def __init__(self, params, *, radius=0.05, edits=1, seed=0):
        self.params = tuple(params)
        if not self.params or any(
            p.device.type != "cpu" or p.dtype not in (torch.float32, torch.float64)
            for p in self.params
        ):
            raise ValueError("expected nonempty CPU float parameters")
        if len({id(p) for p in self.params}) != len(self.params):
            raise ValueError("duplicate parameter")
        self.radius = radius
        self.edits = edits
        self._search = RealSearch(self._flat().tolist(), seed=seed)

    def _flat(self):
        return torch.cat([p.detach().double().reshape(-1) for p in self.params])

    def _copy(self, values):
        offset = 0
        for p in self.params:
            end = offset + p.numel()
            p.copy_(values[offset:end].view_as(p))
            offset = end

    @torch.no_grad()
    def step(self, closure):
        """Score parent and two proposals, install the minimizer, return its loss."""
        before = self._flat()
        rng = torch.get_rng_state()
        proposals = self._search.ask(self.radius, self.edits)
        try:
            candidates = [torch.tensor(p, dtype=torch.float64) for p in proposals]
            self._copy(candidates[0])
            if not torch.equal(before, self._flat()):
                raise RuntimeError(
                    "parameters changed outside ES, recreate the optimizer"
                )
            losses = []
            for values in candidates:
                self._copy(values)
                torch.set_rng_state(rng)
                losses.append(float(closure()))
            winner = self._search.tell(losses)
        except BaseException:
            self._search.cancel()
            self._copy(before)
            torch.set_rng_state(rng)
            raise
        self._copy(candidates[winner])
        return losses[winner]


def _bytes(x):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or not x.is_floating_point()
        or x.numel() == 0
    ):
        raise TypeError("expected a nonempty floating CPU tensor")
    return x.detach().resolve_neg().double().contiguous().numpy().tobytes()


def _values(buf):
    return torch.frombuffer(bytearray(buf), dtype=torch.float64)


class BehaviorES:
    """Recombine disjoint mutations using the measured change in model behavior.

    With rule="ce" return (mean_loss, class_last_logits) from the closure.
    For "mse" return (mean_loss, predictions). An optional third tensor
    records hidden features or states for the second composite proposal.
    The "additive" and "pair" controls need only the scalar loss.

    With one_sided=True use twice as many disjoint supports and estimate
    missing responses by extrapolation, keeping the same evaluation count.

    Setting levels=1 projects parameters onto a per-tensor ternary grid at
    construction. Larger levels use integer codes from -levels to levels.
    levels=0 leaves weights continuous. Supply an eval-mode, side-effect-free
    closure on a fixed batch. External parameter changes require a new optimizer.
    """

    @torch.no_grad()
    def __init__(
        self,
        params,
        *,
        rule="ce",
        blocks=6,
        edits=1,
        radius=0.08,
        levels=0,
        seed=0,
        one_sided=False,
    ):
        from ._native import behavior_grid

        self.params = tuple(params)
        if not self.params or len({id(p) for p in self.params}) != len(self.params):
            raise ValueError("expected unique parameters")
        if any(
            not p.numel()
            or p.device.type != "cpu"
            or p.dtype not in (torch.float32, torch.float64)
            for p in self.params
        ):
            raise TypeError("expected nonempty CPU float32 or float64 parameters")
        if rule not in ("ce", "mse", "additive", "pair"):
            raise ValueError("unknown behavior rule")
        if rule == "pair" and one_sided:
            raise ValueError("pair baseline uses two-sided mutations")
        self.one_sided = one_sided
        if not isinstance(blocks, int) or not 2 <= blocks <= 8:
            raise ValueError("use 2 to 8 disjoint blocks")
        if not isinstance(levels, int) or not 0 <= levels <= 32767:
            raise ValueError("invalid number of integer levels")
        if not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise ValueError("expected unsigned 64-bit seed")
        if (
            not isinstance(edits, int)
            or edits <= 0
            or edits * (1 if rule == "pair" else (2 if one_sided else 1) * blocks)
            > sum(p.numel() for p in self.params)
        ):
            raise ValueError("too many or too few edits for disjoint supports")
        if not 0 < radius < float("inf"):
            raise ValueError("radius must be positive and finite")
        self.rule, self.blocks, self.edits, self.radius = rule, blocks, edits, radius
        self.levels, self.seed = levels, seed
        self.sizes = [p.numel() for p in self.params]
        self.last = {}
        self._round = 0
        self._scales = b""
        raw = self._flat()
        if not torch.isfinite(raw).all():
            raise ValueError("nonfinite initial parameters")
        if levels:
            projected, self._scales = behavior_grid(_bytes(raw), self.sizes, levels)
            self._install(projected)
        self._parent = _bytes(self._flat())

    def _flat(self):
        return torch.cat([p.detach().double().reshape(-1) for p in self.params])

    def _install(self, buf):
        for p, s in zip(self.params, _values(buf).split(self.sizes), strict=True):
            p.copy_(s.view_as(p))

    @property
    def scales(self):
        """One fixed scale per parameter tensor, in parameters() order."""
        return (
            tuple(s[0].item() for s in _values(self._scales).split(self.sizes))
            if self.levels
            else ()
        )

    @torch.no_grad()
    def step(self, closure, *, pairs=1):
        """Return the best verified loss. The pair control caches the parent across pairs."""
        from ._native import MutationBatch, behavior_best

        if (
            not isinstance(pairs, int)
            or pairs < 1
            or (self.rule != "pair" and pairs != 1)
        ):
            raise ValueError("only the pair control supports repeated pairs")
        if _bytes(self._flat()) != self._parent:
            raise RuntimeError("external weight change, recreate BehaviorES")
        rng = torch.get_rng_state()
        calls = 0

        def evaluate(buf):
            nonlocal calls
            self._install(buf)
            torch.set_rng_state(rng)
            calls += 1
            raw = closure()
            if not isinstance(raw, (tuple, list)):
                raw = (raw,)
            if not 1 <= len(raw) <= 3:
                raise ValueError("expected loss, optional output and optional state")
            return float(raw[0]), raw[1:]

        def batch(parent, k, offset=0):
            # One independent stream for each mutation batch, deterministic on retry.
            seed = (self.seed + 0x9E3779B97F4A7C15 * (self._round + offset)) % (1 << 64)
            make = MutationBatch.rays if self.one_sided else MutationBatch
            return make(
                parent, self._scales, self.levels, k, self.edits, self.radius, seed
            )

        try:
            if self.rule == "pair":
                best = self._parent
                value, _ = evaluate(best)
                start = value
                wins = 0
                for i in range(pairs):
                    probes = batch(best, 1, i).probes()
                    losses = [value, evaluate(probes[1])[0], evaluate(probes[2])[0]]
                    winner = behavior_best(losses)
                    wins += int(winner != 0)
                    best, value = probes[winner], losses[winner]
                stats = {"accepted_pairs": wins}
            else:
                group = batch(self._parent, self.blocks)
                probes = group.probes()
                losses, outputs, traces = [], [], []
                shape = None
                classes = 0
                for probe in probes:
                    loss, signals = evaluate(probe)
                    losses.append(loss)
                    if self.rule == "additive":
                        continue
                    if not signals:
                        raise ValueError("behavior search requires raw model outputs")
                    current = tuple(tuple(s.shape) for s in signals)
                    if shape is not None and current != shape:
                        raise ValueError(
                            "all probes must return the same response shapes"
                        )
                    shape = current
                    outputs.append(_bytes(signals[0]))
                    if self.rule == "ce":
                        if signals[0].ndim == 0:
                            raise ValueError("expected class-last logits")
                        classes = signals[0].shape[-1]
                    if len(signals) == 2:
                        traces.append(_bytes(signals[1]))
                start = losses[0]
                choices = group.select(losses, outputs, traces, self.rule, classes)
                actual = [evaluate(c[0])[0] for c in choices]
                winner = behavior_best(losses + actual)
                best, value = (
                    (probes + [c[0] for c in choices])[winner],
                    (losses + actual)[winner],
                )
                stats = {
                    "winner": winner,
                    "best_single": min(losses),
                    "codes": [c[1] for c in choices],
                    "predicted": [c[2] for c in choices],
                    "observed": actual,
                    "drift_squared": [c[3] for c in choices],
                    "blocks_changed": [c[4] for c in choices],
                }
            self._install(best)
            new_parent = _bytes(self._flat())
        except BaseException:
            self._install(self._parent)
            torch.set_rng_state(rng)
            raise
        self._parent = new_parent
        self._round += pairs
        self.last = {"calls": calls, "before": start, "after": value, **stats}
        return value
