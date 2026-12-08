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
