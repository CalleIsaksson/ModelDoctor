"""Opt-in measurements of expected optimizer steps for PyTorch training."""

from collections import defaultdict
from contextlib import contextmanager
import math
from random import Random


PROBE_COLUMNS = ("probe_steps", "probe_grad_fraction", "probe_update_fraction",
                 "probe_initial_zero_fraction", "probe_initial_std")


class StepProbe:
    """Sample up to 32 entries per trainable tensor without altering training."""

    def __init__(self, model, *, every_n_steps=1):
        if type(every_n_steps) is not int or every_n_steps < 1:
            raise ValueError("every_n_steps must be a positive integer.")
        self.every_n_steps = every_n_steps
        # A private RNG avoids coupling the sample schedule to the training RNG.
        self._rng = Random(31)
        self._attempts = self._next_sample = 0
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
        self._steps = self._gradient_total = 0
        self._update_total = {}

    def _sample(self, param, offsets):
        values = param.detach()
        if values.is_contiguous():
            return values.view(-1).index_select(0, offsets)
        return values[self._torch.unravel_index(offsets, values.shape)]

    @contextmanager
    def measure(self):
        """Wrap an expected update after backward and before clearing gradients."""
        # Always include the first step, even for an epoch shorter than the interval.
        step = self._attempts
        self._attempts += 1
        if step != self._next_sample:
            yield
            return
        # Jitter inside each subsequent block so periodic failures cannot always
        # fall between two fixed-stride observations.
        n = self.every_n_steps
        self._next_sample = step + 1 if n == 1 else (step // n + 1) * n + self._rng.randrange(n)
        torch = self._torch
        before = [self._sample(param, offsets) for param, offsets in self._parameters]
        gradients = sum(param.grad is not None for param, _ in self._parameters)
        yield
        changed = defaultdict(list)
        for (param, offsets), previous in zip(self._parameters, before):
            changed[param.device].append(torch.count_nonzero(self._sample(param, offsets) != previous))
        # Keep counters on-device until the epoch boundary. int(cuda_tensor) synchronizes.
        for device, counts in changed.items():
            total = torch.stack(counts).sum()
            self._update_total[device] = self._update_total.get(device, 0) + total
        self._gradient_total += gradients
        self._steps += 1

    def end_epoch(self):
        """Return the epoch's measured scalars and reset the step counts."""
        self._attempts = self._next_sample = 0
        steps = self._steps
        result = {
            "probe_steps": steps,
            "probe_grad_fraction": self._gradient_total / (steps * len(self._parameters)) if steps else None,
            "probe_update_fraction": sum(map(int, self._update_total.values())) / (steps * self._sample_count) if steps else None,
            "probe_initial_zero_fraction": self._initial_zero_fraction,
            "probe_initial_std": self._initial_std if math.isfinite(self._initial_std) else None,
        }
        self._steps = self._gradient_total = 0
        self._update_total = {}
        return result
