"""Local, opt-in PyTorch checks. No uploader, hooks on the optimizer only."""

from collections import Counter
import math
from random import Random
import sys


def _terminal(event):
    where = f"step {event['step']}" if event["step"] is not None else f"loss observation {event['observation']}"
    if event["epoch"] is not None:
        where = f"epoch {event['epoch']}, {where}"
    print(f"[ModelDoctor | {where}] {event['message']}\nCheck: {event['check']}",
          file=sys.stderr, flush=True)


def watch(model, optimizer, *, every_n_steps=50, on_alert=None):
    """Monitor one dense, single-device PyTorch optimizer. Close to detach.

    Call observe(loss, epoch=...) on every loss you want checked. Optimizer
    hooks alone cannot see a loss, a skipped step or an epoch boundary.
    """
    return TrainingMonitor(model, optimizer, every_n_steps, on_alert)


class TrainingMonitor:
    def __init__(self, model, optimizer, interval, on_alert):
        import torch

        if type(interval) is not int or interval < 1:
            raise ValueError("every_n_steps must be a positive integer")
        if on_alert is not None and not callable(on_alert):
            raise TypeError("on_alert must be callable")
        if not isinstance(model, torch.nn.Module) or not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("watch requires a PyTorch model and optimizer")
        if isinstance(optimizer, torch.optim.LBFGS):
            raise ValueError("Closure-based optimizer steps are not supported")
        owned = {id(p) for p in model.parameters()}
        params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad and p.numel()]
        if not params or any(id(p) not in owned for p in params):
            raise ValueError("The optimizer must update trainable parameters of this model")
        if len({p.device for p in params}) != 1 or any(
                p.layout != torch.strided or p.is_meta or not p.is_floating_point() for p in params):
            raise ValueError("Use dense, floating-point parameters on a single device")
        self._params = []
        for p in params:
            count = min(p.numel(), 32)
            offsets = torch.arange(count, device=p.device) * p.numel() // count
            self._params.append((p, offsets))
        self._disabled = False
        self._torch = torch
        self._notify = _terminal if on_alert is None else on_alert
        self._interval = interval
        self._rng = Random(31)
        self._next = 1
        self._before = None
        self._last_loss = self._last_norm = self._epoch = None
        self._expecting = False
        self._stalled = self._missing = 0
        self._steps = self._observations = self._samples = 0
        self._active = set()
        self._counts = Counter()
        self._last_alert = None
        self._closed = False
        self._hooks = [optimizer.register_step_pre_hook(self._pre)]
        try:
            self._hooks.append(optimizer.register_step_post_hook(self._post))
        except Exception:
            self.close()
            raise

    def _check(self, code, triggered, message, check, *, loss_event=False):
        if not triggered:
            self._active.discard(code)
            return
        if code in self._active:
            return
        self._active.add(code)
        self._counts[code] += 1
        event = dict(code=code, epoch=self._epoch, step=None if loss_event else self._steps,
                     observation=self._observations, message=message, check=check)
        self._last_alert = event
        try:
            self._notify(event.copy())
        except Exception:
            # Even a failing callback must not interrupt training.
            self._counts["notification_error"] += 1
            if self._notify is not _terminal:
                self._notify = _terminal
                try:
                    _terminal(event)
                except Exception:
                    pass

    def _check_expected(self):
        self._check("missing_step", self._expecting,
                    "No optimizer step observed after the previous loss.",
                    "Verify optimizer.step() runs. Check intentional accumulation and AMP skips.",
                    loss_event=True)

    def observe(self, loss, *, epoch=None, expect_step=False):
        """Check a scalar immediately. expect_step opts into one update per observation."""
        if self._closed:
            raise RuntimeError("Monitor is closed")
        if epoch is not None and (type(epoch) is not int or epoch < 0):
            raise ValueError("epoch must be a nonnegative integer")
        if self._torch.is_tensor(loss):
            if loss.numel() != 1:
                raise ValueError("Pass a scalar loss")
            loss = loss.detach().item()
        value = float(loss)
        self._check_expected()
        self._epoch = epoch
        self._observations += 1
        self._expecting = expect_step and not self._disabled
        previous = "" if self._last_loss is None else f" Last finite loss: {self._last_loss:.6g}."
        self._check("non_finite_loss", not math.isfinite(value),
                    f"Non-finite training loss: {value}.{previous}",
                    "Inspect inputs, learning rate and mixed precision. Replay the batch in FP32.",
                    loss_event=True)
        if math.isfinite(value):
            self._last_loss = value

    def _snapshot(self):
        values = []
        for p, offsets in self._params:
            tensor = p.detach()
            sample = (tensor.view(-1).index_select(0, offsets) if tensor.is_contiguous()
                      else tensor[self._torch.unravel_index(offsets, tensor.shape)])
            values.append(sample.double() if p.dtype == self._torch.float64 else sample.float())
        return self._torch.cat(values)

    def _pre(self, optimizer, args, kwargs):
        self._steps += 1
        self._expecting = False
        self._before = None
        if self._disabled or self._steps < self._next:
            return
        n = self._interval
        self._next = self._steps + 1 if n == 1 else ((self._steps - 1) // n + 1) * n + 1 + self._rng.randrange(n)
        try:
            self._inspect_gradients()
        except Exception as error:
            self._disable(error)

    def _inspect_gradients(self):
        torch = self._torch
        gradients = [p.grad.detach() for p, _ in self._params if p.grad is not None]
        self._samples += 1
        self._missing = 0 if gradients else self._missing + 1
        self._check("missing_gradients", self._missing >= 3,
                    "No gradients at three sampled optimizer steps.",
                    "Inspect backward(), detached tensors and zero_grad() ordering.")
        if not gradients:
            self._stalled = 0
            return
        if any(g.layout != torch.strided for g in gradients):
            raise ValueError("Sparse gradients are unsupported")
        norms = [torch.linalg.vector_norm(g, dtype=torch.float64 if g.dtype == torch.float64
                                          else torch.float32) for g in gradients]
        norm = torch.linalg.vector_norm(torch.stack(norms)).item()
        self._check("non_finite_grad_norm", not math.isfinite(norm),
                    f"Non-finite gradient norm: {norm}.",
                    "Replay in FP32 and inspect gradients before and after unscaling.")
        if not math.isfinite(norm) or norm == 0:
            self._stalled = 0
            return
        previous = self._last_norm
        if previous is not None:
            self._check("gradient_spike", norm >= 100 * previous and norm >= 10,
                        f"Sampled gradient norm jumped from {previous:.5g} to {norm:.5g}.",
                        "Inspect the batch, learning rate and gradient clipping.")
        self._last_norm = norm
        self._before = self._snapshot()

    def _post(self, optimizer, args, kwargs):
        before, self._before = self._before, None
        if before is None:
            return
        try:
            after = self._snapshot()
            finite, changed = self._torch.stack([after.isfinite().all(), (after != before).any()]).tolist()
            self._check("non_finite_weights", not finite, "Non-finite sampled weights after step.",
                        "Inspect the update magnitude, optimizer state and learning rate.")
            self._stalled = self._stalled + 1 if finite and not changed else 0
            self._check("unchanged_weights", self._stalled >= 3,
                        "Nonzero gradients but sampled weights stayed unchanged for three sampled steps.",
                        "Inspect the learning rate, parameter groups and update precision.")
        except Exception as error:
            self._disable(error)

    def _disable(self, error):
        self._check("monitor_error", True, f"Optimizer checks disabled ({type(error).__name__}).",
                    "Use a standard eager optimizer with dense gradients and fixed parameter groups.")
        # PyTorch is iterating the hooks. Only remove them during close().
        self._disabled = True
        self._before = None
        self._expecting = False

    def summary(self):
        """Return bounded, JSON-safe counters and the latest notification."""
        return {"optimizer_steps": self._steps, "sampled_steps": self._samples,
                "loss_observations": self._observations, "alerts": dict(self._counts),
                "last_alert": self._last_alert.copy() if self._last_alert else None}

    def close(self):
        if not self._closed:
            self._closed = True
            for handle in self._hooks:
                handle.remove()
            self._hooks.clear()
            self._params.clear()
            self._before = None
            self._check_expected()
        return self.summary()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self._expecting = False
        self.close()
