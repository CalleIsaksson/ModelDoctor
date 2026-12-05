"""Opt-in measurements of expected optimizer steps for PyTorch training."""

from collections import defaultdict
from contextlib import contextmanager
import math


PROBE_COLUMNS = ("probe_steps", "probe_grad_fraction", "probe_update_fraction",
                 "probe_initial_zero_fraction", "probe_initial_std")


class StepProbe:
    """Sample up to 32 entries per trainable tensor without altering training."""

    def __init__(self, model):
        import torch

        self._torch = torch
        self._parameters = []
        for param in model.parameters():
            if not param.requires_grad or not param.numel():
                continue
            if param.layout != torch.strided:
                raise ValueError("StepProbe requires dense trainable parameters.")
            count = min(param.numel(), 32)
            offsets = torch.arange(count, device=param.device) * param.numel() // count
            self._parameters.append((param, offsets))
        if not self._parameters:
            raise ValueError("StepProbe needs at least one trainable parameter tensor.")
        initial = torch.cat([self._sample(param, offsets).float().cpu()
                             for param, offsets in self._parameters])
        self._sample_count = initial.numel()
        self._initial_zero_fraction = float((initial == 0).float().mean())
        self._initial_std = float(initial.std(unbiased=False))
        self._steps = self._gradient_total = self._update_total = 0

    def _sample(self, param, offsets):
        values = param.detach()
        if values.is_contiguous():
            return values.view(-1).index_select(0, offsets)
        return values[self._torch.unravel_index(offsets, values.shape)]

    @contextmanager
    def measure(self):
        """Wrap an expected update after backward and before clearing gradients."""
        torch = self._torch
        before = [self._sample(param, offsets) for param, offsets in self._parameters]
        gradients = sum(param.grad is not None for param, _ in self._parameters)
        yield
        changed = defaultdict(list)
        for (param, offsets), previous in zip(self._parameters, before):
            changed[param.device].append(torch.count_nonzero(self._sample(param, offsets) != previous))
        self._update_total += sum(int(torch.stack(counts).sum()) for counts in changed.values())
        self._gradient_total += gradients
        self._steps += 1

    def end_epoch(self):
        """Return the epoch's measured scalars and reset the step counts."""
        steps = self._steps
        result = {
            "probe_steps": steps,
            "probe_grad_fraction": self._gradient_total / (steps * len(self._parameters)) if steps else None,
            "probe_update_fraction": self._update_total / (steps * self._sample_count) if steps else None,
            "probe_initial_zero_fraction": self._initial_zero_fraction,
            "probe_initial_std": self._initial_std if math.isfinite(self._initial_std) else None,
        }
        self._steps = self._gradient_total = self._update_total = 0
        return result
