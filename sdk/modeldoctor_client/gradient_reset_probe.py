"""Observe gradient carry-over at the start of intended optimizer windows."""

from collections import defaultdict


RESET_COLUMNS = ("reset_windows", "reset_windows_with_gradients")


class GradientResetProbe:
    """Sample dense gradients before the first backward in each update window."""

    def __init__(self, model):
        import torch

        self._torch = torch
        self._parameters = [
            (param, torch.arange(min(param.numel(), 32), device=param.device)
             * param.numel() // min(param.numel(), 32))
            for param in model.parameters() if param.requires_grad and param.numel()
        ]
        if not self._parameters:
            raise ValueError("GradientResetProbe needs trainable parameters.")
        self._windows = self._dirty_windows = 0
        self._unsupported = False

    def observe_start(self):
        """Call before backward on the first batch of an intended update."""
        grads = defaultdict(list)
        torch = self._torch
        for param, offsets in self._parameters:
            if param.grad is None:
                continue
            values = param.grad.detach()
            if values.layout != torch.strided:
                self._unsupported = True
                return
            sample = (values.view(-1).index_select(0, offsets) if values.is_contiguous()
                      else values[torch.unravel_index(offsets, values.shape)])
            grads[values.device].append(torch.any(sample != 0))
        self._dirty_windows += any(bool(torch.stack(flags).any()) for flags in grads.values())
        self._windows += 1

    def end_epoch(self):
        result = dict(zip(RESET_COLUMNS, (self._windows, self._dirty_windows), strict=True))
        if self._unsupported:
            result = dict.fromkeys(RESET_COLUMNS)
        self._windows = self._dirty_windows = 0
        self._unsupported = False
        return result
