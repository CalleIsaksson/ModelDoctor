"""Local, opt-in PyTorch checks. No uploader, optional forward hooks."""

from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
from random import Random
import sys
from tempfile import NamedTemporaryFile


_WEIGHT_VERIFY_BUDGET = 1_048_576
_WEIGHT_BLOCK = 65_536
_GRADIENT_PEAK_HALFLIFE = 32


_PEAK_DECAY = tuple(2.0 ** (-age / _GRADIENT_PEAK_HALFLIFE)
                    for age in range(_GRADIENT_PEAK_HALFLIFE))


def _recent_peak(value, previous_step, step):
    """Discount each peak by its age in optimizer steps."""
    if step <= previous_step:
        return value
    halves, remainder = divmod(step - previous_step, _GRADIENT_PEAK_HALFLIFE)
    return math.ldexp(value * _PEAK_DECAY[remainder], -halves)

# Order checks by how directly the observed symptom supports them.
_INCIDENT_CHECKS = {
    "partial_missing_gradients": (
        "Check whether this parameter is detached or disabled with requires_grad.",
        "Check whether this branch runs under no_grad.",
        "Check whether the layer output contributes to the training loss.",
    ),
    "missing_gradients": (
        "Check whether backward ran before the optimizer update.",
        "Check for detach, no_grad or a branch that does not reach the loss.",
    ),
    "partial_vanishing_gradients": (
        "Check for gradient masks, saturation or an inactive path.",
        "Compare the gradient before and after clipping or unscaling.",
    ),
    "missing_optimizer_params": (
        "Check how optimizer parameter groups were built.",
        "Check whether the parameters intentionally belong to another optimizer.",
    ),
    "partial_zero_lr": (
        "Check the affected optimizer group's scheduler, warmup and configured rate.",
        "Confirm whether the zero rate is intentional.",
    ),
    "suspected_weight_stall": (
        "Check for sparse or localized updates outside the measured positions.",
        "Compare exact weights before and after an update to verify a stall.",
    ),
    "non_finite_grad_norm": (
        "Check where non-finite backward values first appear.",
        "Replay the affected batch in FP32 and compare loss scaling and clipping.",
    ),
    "accumulation_mismatch": (
        "Check optimizer.step() placement relative to microbatch backward calls.",
        "Confirm the declared length of the final accumulation window.",
    ),
}


def _terminal(event):
    where = f"step {event['step']}" if event["step"] is not None else f"loss observation {event['observation']}"
    if event["epoch"] is not None:
        where = f"epoch {event['epoch']}, {where}"
    if "next_step" in event:
        where = f"before optimizer step {event['next_step']}"
    if event.get("delivered_step", event["step"]) != event["step"]:
        where += f", delivered at step {event['delivered_step']}"
    if event.get("layer"):
        where += f", layer {event['layer']}"
    print(f"[ModelDoctor | {where}] {event['message']}\nNext: {event['check']}",
          file=sys.stderr, flush=True)


def _read_reference(path, named):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("Could not read the healthy reference") from error
    if not isinstance(data, dict) or type(data.get("format")) is not int or data["format"] != 1:
        raise ValueError("Unsupported healthy reference format")
    params = data.get("parameters")
    if not isinstance(params, dict) or not params:
        raise ValueError("The reference must contain active parameters")
    for name, shape in params.items():
        if (name not in named or not isinstance(shape, list) or any(type(n) is not int for n in shape)
                or list(named[name].shape) != shape):
            raise ValueError(f"Reference parameter does not match this model: {name}")
    return set(params)


def watch(model, optimizer, *, every_n_steps=None, on_alert=None, expected_layers=(), ignore_layers=(),
          loss_batch_size=1, activation_layers=(), learn_steps=None, relu_channel_dims=None,
          cuda_memory_limit_mib=None, gradient_batch_size=None, mode=None, reference=None, report=False,
          profile="balanced"):
    """Monitor one dense, single-device PyTorch optimizer. Close to detach.

    By default check the first 16 steps, then sample each 50-step block.
    Declared layers get a gradient norm check at every step in auto mode.
    CUDA automatic mode buffers eight steps by default. Set
    gradient_batch_size=1 for immediate updates.
    This can delay their warnings by up to gradient_batch_size - 1 steps.
    It does not retroactively sample weights when a norm changes.
    Set every_n_steps explicitly to use fixed-size blocks from the start.
    Use learn_steps to infer active layers from a known-good start.
    Call observe(loss, epoch=...) on every loss you want checked. Optimizer
    hooks alone cannot see a loss, a skipped step or an epoch boundary.
    """
    if profile not in ("light", "balanced", "deep"):
        raise ValueError("profile must be light, balanced or deep")
    if profile == "light" and (mode == "debug" or every_n_steps is not None or gradient_batch_size not in (None, 1)):
        raise ValueError("The light profile uses automatic sampling and immediate gradient reads")
    if profile == "deep" and every_n_steps not in (None, 1):
        raise ValueError("The deep profile checks every step")
    if mode not in (None, "auto", "debug", "reference"):
        raise ValueError("mode must be auto, debug or reference")
    if mode == "reference" and reference is None:
        raise ValueError("Reference mode requires a healthy reference file")
    if reference is not None and (mode not in (None, "reference") or expected_layers or learn_steps):
        raise ValueError("Supply the reference instead of expected_layers or learn_steps")
    if mode == "debug":
        if every_n_steps not in (None, 1) or learn_steps:
            raise ValueError("Debug mode checks every step without a learning window")
        every_n_steps = 1
    elif mode in ("auto", "reference") and every_n_steps is not None:
        raise ValueError("Set every_n_steps without a named mode to override sampling")
    if learn_steps is None:
        learn_steps = 16 if reference is None and not expected_layers and every_n_steps is None else 0
    return TrainingMonitor(model, optimizer, every_n_steps, on_alert, expected_layers, ignore_layers,
                           loss_batch_size, activation_layers, learn_steps, relu_channel_dims,
                           cuda_memory_limit_mib, gradient_batch_size, reference, report, profile)


class TrainingMonitor:
    def __init__(self, model, optimizer, interval, on_alert, expected_layers, ignore_layers,
                 loss_batch_size, activation_layers, learn_steps, relu_channel_dims, cuda_memory_limit_mib,
                 gradient_batch_size, reference, report, profile):
        import torch

        if type(loss_batch_size) is not int or not 1 <= loss_batch_size <= 256:
            raise ValueError("loss_batch_size must be an integer from 1 to 256")
        if gradient_batch_size is not None and (type(gradient_batch_size) is not int
                                                 or not 1 <= gradient_batch_size <= 64):
            raise ValueError("gradient_batch_size must be an integer from 1 to 64")
        self._profile = profile
        self._gradient_batch_size = gradient_batch_size
        self._next_gradient = 1
        self._deferred = []
        self._batch_size = loss_batch_size
        self._pending = []
        self._auto = interval is None
        if self._auto:
            interval = 50
        if type(interval) is not int or interval < 1:
            raise ValueError("every_n_steps must be a positive integer")
        if on_alert is not None and not callable(on_alert):
            raise TypeError("on_alert must be callable")
        if not isinstance(model, torch.nn.Module) or not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("watch requires a PyTorch model and optimizer")
        if isinstance(optimizer, torch.optim.LBFGS):
            raise ValueError("Closure-based optimizer steps are not supported")
        named = dict(model.named_parameters())
        groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        if not groups or not set(groups).issubset({id(p) for p in named.values()}):
            raise ValueError("The optimizer must update parameters of this model")
        reference_parameters = _read_reference(reference, named) if reference is not None else set()
        self._reference_mode = reference is not None
        self._expected = {expected_layers} if isinstance(expected_layers, str) else set(expected_layers)
        self._expected.update(name.rpartition(".")[0] or "<root>" for name in reference_parameters)
        if type(learn_steps) is not int or (learn_steps != 0 and learn_steps < 3):
            raise ValueError("learn_steps must be zero or an integer of at least 3")
        if learn_steps and (self._expected or not self._auto):
            raise ValueError("Use learn_steps with automatic sampling and no explicit expected_layers")
        self._learn_steps = learn_steps
        self._learned_layers = ()
        self._learned_parameters = {}
        ignored = {ignore_layers} if isinstance(ignore_layers, str) else set(ignore_layers)
        layers = {name.rpartition(".")[0] or "<root>" for name in named}
        if (self._expected | ignored) - layers or self._expected & ignored:
            raise ValueError("Use distinct names of modules with direct parameters")
        self._params, self._names, self._groups, self._layers = [], [], [], {}
        devices = set()
        for name, p in named.items():
            layer = name.rpartition(".")[0] or "<root>"
            if layer in ignored or not p.numel() or (not p.requires_grad and layer not in self._expected):
                continue
            devices.add(p.device)
            if len(devices) > 1 or p.layout != torch.strided or p.is_meta or not p.is_floating_point():
                raise ValueError("Use dense, floating-point parameters on a single device")
            count = min(p.numel(), 32)
            offsets = torch.arange(count, device=p.device) * p.numel() // count
            self._layers.setdefault(layer, []).append(len(self._params))
            self._params.append((p, offsets))
            self._names.append(name)
            self._groups.append(groups.get(id(p)))
        if not self._params:
            raise ValueError("No parameters to monitor")
        # Only read Python metadata here. Tensor rates require a device sync.
        self._unmanaged = [i for i, g in enumerate(self._groups) if g is None]
        self._rate_groups = list({id(g): g for g in self._groups if g is not None}.values())
        self._required_params = {
            name: [self._params[i][0] for i in indices]
            for name, indices in self._layers.items() if name in self._expected
        }
        self._expected_indices = {
            name: tuple(i for i in self._layers[name]
                        if (self._names[i] in reference_parameters if self._reference_mode
                            else self._params[i][0].requires_grad))
            for name in self._required_params
        }
        self._parameter_peaks = {}
        self._partial_gradient_streaks = {}
        self._gradient_steps = 0
        self._verify_weights = set()
        self._verification_cursor = 0
        self._block_checks = {}
        self._current_blocks = set()
        self._weight_block_checks = 0
        self._offset_banks = []
        for p, offsets in self._params:
            size = p.numel()
            if size > offsets.numel():
                # Precompute phases in one transfer. Use the same view before and after the step.
                base = torch.arange(offsets.numel()) * size // offsets.numel()
                shifts = torch.arange(16) * 7919 % size
                self._offset_banks.append((base + shifts[:, None]).remainder(size).to(p.device))
            else:
                self._offset_banks.append(None)
        self._step_offsets = []
        self._expanded_checks = self._unverified_checks = 0
        # Learn only fully managed layers, never a branch owned by another optimizer.
        self._candidates = {name for name, indices in self._layers.items()
                            if all(self._groups[i] is not None for i in indices)} if learn_steps else set()
        self._parameter_candidates = {i for name in self._candidates for i in self._layers[name]}
        self._device = next(iter(devices))
        self._device_type = self._device.type
        if self._gradient_batch_size is None:
            buffered = self._device_type == "cuda" and self._auto and self._profile == "balanced"
            self._gradient_batch_size = 8 if buffered else 1
        if cuda_memory_limit_mib is not None:
            if self._device_type != "cuda":
                raise ValueError("cuda_memory_limit_mib requires a CUDA model")
            if type(cuda_memory_limit_mib) not in (int, float) or not math.isfinite(cuda_memory_limit_mib) or cuda_memory_limit_mib <= 0:
                raise ValueError("Use a positive finite CUDA allocation limit in MiB")
        self._memory_limit = cuda_memory_limit_mib
        self._memory_peak = None
        self._status = self._last_sample = None
        self._max_gap = 0
        self._states = {name: LayerState() for name in self._layers}
        self._disabled = False
        self._torch = torch
        self._notify = _terminal if on_alert is None else on_alert
        self._interval = interval
        self._rng = Random(31)
        self._next = self._regular = 1
        self._before = None
        self._last_loss = self._last_norm = self._epoch = None
        self._expecting = False
        self._steps = self._observations = self._samples = 0
        self._active = set()
        self._counts = Counter()
        self._last_alert = None
        self._closed = False
        self._step_running = False
        self._interrupted = False
        self._print_report = report
        self._forward_checks = 0
        self._reset_checks = 0
        self._memory_checks = 0
        self._window = None
        self._dirty_windows = Counter()
        self._reset_failed = False
        self._scale_drops = self._last_amp_step = self._amp_checks = self._amp_skips = 0
        self._hooks = [optimizer.register_step_pre_hook(self._pre)]
        try:
            self._hooks.append(optimizer.register_step_post_hook(self._post))
            names = [activation_layers] if isinstance(activation_layers, str) else activation_layers
            modules = dict(model.named_modules())
            dims = {} if relu_channel_dims is None else dict(relu_channel_dims)
            for name in set(names) | set(dims):
                if not name or name not in modules:
                    raise ValueError(f"Unknown activation layer: {name}")
                if name in dims and (type(dims[name]) is not int or not isinstance(modules[name], torch.nn.ReLU)):
                    raise ValueError("Use integer channel dimensions on named ReLU modules")
                self._hooks.append(modules[name].register_forward_hook(self._activation_hook(name, dims.get(name))))
        except Exception:
            self.close()
            raise

    def _check(self, code, triggered, message, check, *, loss_event=False, layer=None, dedupe=None, **details):
        key = (code, layer) if dedupe is None else (code, layer, dedupe)
        if not triggered:
            self._active.discard(key)
            return
        if key in self._active:
            return
        self._active.add(key)
        self._counts[code] += 1
        event = dict(code=code, epoch=self._epoch, step=None if loss_event else self._steps,
                     observation=self._observations, message=message, check=check, layer=layer, **details)
        if "next_step" in event:
            event["step"] = None
            event["epoch"] = None
        if "measured_step" in event:
            event["delivered_step"] = self._steps
            event["step"] = event.pop("measured_step")
        if "recorded" in event:
            event["epoch"], event["observation"] = event.pop("recorded")
        candidates = _INCIDENT_CHECKS.get(code)
        if code == "unchanged_weights":
            candidates = _INCIDENT_CHECKS["partial_zero_lr"] if event.get("zero_learning_rate") else (
                "Check whether the optimizer applies an update to these parameters.",
                "Check whether the update is too small to change the stored precision.",
            )
        if candidates:
            event["ranked_checks"] = list(candidates)
        self._last_alert = event
        try:
            self._notify(deepcopy(event))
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
        """Check a scalar, optionally batching tensor reads. expect_step opts into one update per observation."""
        if self._closed:
            raise RuntimeError("Monitor is closed")
        if epoch is not None and (type(epoch) is not int or epoch < 0):
            raise ValueError("epoch must be a nonnegative integer")
        tensor = self._torch.is_tensor(loss)
        if tensor and loss.numel() != 1:
            raise ValueError("Pass a scalar loss")
        self._check_expected()
        self._epoch = epoch
        self._observations += 1
        self._expecting = expect_step and not self._disabled
        if tensor and self._batch_size > 1:
            if self._pending and loss.device != self._pending[0][0].device:
                self.flush()
            self._pending.append((loss.detach().reshape(()).clone(), epoch, self._observations))
            if len(self._pending) >= self._batch_size:
                self.flush()
        else:
            if self._pending:
                self.flush()
            self._loss(float(loss.detach().item() if tensor else loss), epoch, self._observations)

    def flush(self):
        """Check pending gradient and loss measurements at their original positions."""
        if self._deferred:
            try:
                self._drain_gradients()
            except Exception as error:
                self._disable(error)
        if self._pending:
            batch, self._pending = self._pending, []
            values = self._torch.stack([item[0] for item in batch]).tolist()
            for value, (_, epoch, index) in zip(values, batch):
                self._loss(value, epoch, index)

    def _loss(self, value, epoch, index):
        previous = "" if self._last_loss is None else f" Last finite loss: {self._last_loss:.6g}."
        self._check("non_finite_loss", not math.isfinite(value),
                    f"Non-finite training loss: {value}.{previous}",
                    "Inspect inputs, learning rate and mixed precision. Replay the batch in FP32.",
                    loss_event=True, recorded=(epoch, index))
        if math.isfinite(value):
            self._last_loss = value

    def _activation_hook(self, name, channel_dim):
        inactive = 0
        streak = None
        failed = False

        def channels(values, valid):
            nonlocal streak
            if valid and not -values.ndim <= channel_dim < values.ndim:
                self._check("invalid_channel_dim", True, "ReLU channel axis outside tensor rank.",
                            "Use 1 for NCHW or -1 for features on the last axis.",
                            layer=name, next_step=self._steps + 1)
                valid = False
            if not valid:
                streak = None
                self._active.discard(("inactive_relu_channels", name))
                return
            rows = values.movedim(channel_dim, 0).reshape(values.size(channel_dim), -1)
            live = rows.ne(0).any(dim=1)
            if streak is None or streak.shape != live.shape or streak.device != live.device:
                streak = self._torch.zeros_like(live, dtype=self._torch.int32)
            streak = (streak + 1).masked_fill_(live, 0)
            quiet = (streak >= 8).nonzero().flatten()
            count, total = quiet.numel(), rows.size(0)
            self._check("inactive_relu_channels", count * 2 >= total,
                        f"{count}/{total} ReLU channels silent for at least eight checked forwards.",
                        "Inspect pre-activations, bias and masking. Confirm on representative batches.",
                        layer=name, next_step=self._steps + 1, inactive_channels=count, channels=total,
                        example_indices=quiet[:8].tolist())


        def tensors(value, path="output"):
            if self._torch.is_tensor(value):
                if value.numel():
                    yield path, value.detach()
            elif isinstance(value, (tuple, list, dict)):
                entries = value.items() if isinstance(value, dict) else enumerate(value)
                for key, child in entries:
                    yield from tensors(child, f"{path}[{key!r}]")

        def inspect(module, inputs, output):
            nonlocal inactive, failed
            if failed or self._closed or self._disabled or not module.training:
                return
            if not self._auto and self._steps + 1 < self._next:
                return
            try:
                leaves = list(tensors(output))
                self._check("unsupported_output", not leaves, "No nonempty activation tensor.",
                            "Select a module returning tensors or nested tuples, lists or dictionaries.",
                            layer=name, next_step=self._steps + 1)
                if not leaves:
                    inactive = 0
                    if channel_dim is not None:
                        channels(None, False)
                    return
                self._forward_checks += 1
                bad = [path for path, values in leaves if not values.isfinite().all().item()]
                self._check("non_finite_activation", bool(bad),
                            "Non-finite forward output in " + ", ".join(bad) + ".",
                            "Inspect this module's inputs and replay in FP32.", layer=name,
                            output_paths=bad, next_step=self._steps + 1)
                if isinstance(module, self._torch.nn.ReLU):
                    values = leaves[0][1]
                    inactive = inactive + 1 if not bad and not values.ne(0).any().item() else 0
                    if channel_dim is not None:
                        channels(values, not bad and not inactive)
                    self._check("inactive_relu", inactive >= 3, "All outputs zero on three checked forwards.",
                                "Check input scale, masks and bias before assuming a dead ReLU.",
                                layer=name, next_step=self._steps + 1)
            except Exception as error:
                failed = True
                self._check("activation_error", True, f"Activation check stopped ({type(error).__name__}).",
                            "Check this module's output format. Other layers remain monitored.",
                            layer=name, next_step=self._steps + 1)
        return inspect

    def _finish_window(self):
        window, self._window = self._window, None
        if window is None or self._disabled:
            return
        batches = self._observations - window["start"]
        updates = self._steps - window["step"]
        expected = window["expected"]
        attempts = updates + window["skips"]
        wrong = batches != expected or attempts != 1 or window["at_update"] != expected
        self._check("accumulation_mismatch", wrong,
                    f"Expected {expected} microbatches then one update. Observed {batches} losses, "
                    f"{updates} optimizer calls and {window['skips']} AMP skips.",
                    "Check loss observation count and optimizer.step() placement. Adjust the final short window.",
                    recorded=(window["epoch"], self._observations), expected_batches=expected,
                    observed_batches=batches, optimizer_calls=updates, batches_at_update=window["at_update"])

    def begin_window(self, *, epoch=None, expected_batches=None):
        """Call after each intended reset. With a target, observe one loss per microbatch."""
        if self._closed:
            raise RuntimeError("Monitor is closed")
        if expected_batches is not None and (type(expected_batches) is not int or expected_batches < 1):
            raise ValueError("expected_batches must be a positive integer")
        if epoch is not None and (type(epoch) is not int or epoch < 0):
            raise ValueError("epoch must be a nonnegative integer")
        self._finish_window()
        self._epoch = epoch
        if expected_batches is not None:
            self._window = dict(start=self._observations, step=self._steps, epoch=epoch,
                                expected=expected_batches, skips=0, at_update=None)
        if self._disabled:
            return
        if not self._reset_failed:
            try:
                self._check_reset()
                self._reset_checks += 1
            except Exception as error:
                self._reset_failed = True
                self._check("reset_check_error", True, f"Gradient reset checks stopped ({type(error).__name__}).",
                            "Check gradient layout. Other checks remain enabled.", next_step=self._steps + 1)

    def _check_reset(self):
        flags, owners = [], []
        for i, ((p, offsets), group) in enumerate(zip(self._params, self._groups)):
            if group is None or p.grad is None or p.grad.layout != self._torch.strided:
                continue
            grad = p.grad.detach()
            sample = (grad.view(-1).index_select(0, offsets) if grad.is_contiguous()
                      else grad[self._torch.unravel_index(offsets, grad.shape)])
            flags.append(sample.ne(0).any())
            owners.append(self._names[i].rpartition(".")[0] or "<root>")
        dirty = set()
        if flags:
            dirty.update(layer for layer, flag in zip(owners, self._torch.stack(flags).tolist()) if flag)
        self._dirty_windows = Counter({layer: self._dirty_windows[layer] + 1 for layer in dirty})
        layers = sorted(layer for layer, count in self._dirty_windows.items() if count >= 3)
        self._check("gradient_carryover", bool(layers),
                    "Nonzero gradients at three successive window starts in " + ", ".join(layers) + ".",
                    "Check zero_grad() before the first backward in each accumulation window.",
                    layers=layers, next_step=self._steps + 1)

    @contextmanager
    def amp_update(self, scaler):
        """Wrap one scaler.step(optimizer) and scaler.update() pair. Never perform the update."""
        if self._closed:
            raise RuntimeError("Monitor is closed")
        self._last_amp_step = self._steps
        before = scaler.get_scale()
        yield
        self.observe_amp(before, scaler.get_scale())

    def observe_amp(self, before_scale, after_scale):
        """Report scaler changes after each GradScaler update for a single optimizer."""
        if self._closed:
            raise RuntimeError("Monitor is closed")
        skipped = before_scale > after_scale and self._steps == self._last_amp_step
        self._last_amp_step = self._steps
        self._amp_checks += 1
        if skipped:
            self._amp_skips += 1
            self._expecting = False
        if skipped and self._window is not None:
            self._window["skips"] += 1
            self._window["at_update"] = self._observations - self._window["start"]
        self._scale_drops = self._scale_drops + 1 if skipped else 0
        self._check("amp_skips", self._scale_drops >= 3,
                    "Three consecutive scale drops without an optimizer step.",
                    "Check overflow, initial scale and unscaled gradients. Replay in FP32.",
                    next_step=self._steps + 1, consecutive_skips=self._scale_drops,
                    before_scale=float(before_scale), after_scale=float(after_scale))

    def _snapshot(self):
        values = []
        for (p, _), offsets in zip(self._params, self._step_offsets):
            tensor = p.detach()
            if offsets is None:
                sample = tensor.reshape(-1)
            else:
                sample = (tensor.view(-1).index_select(0, offsets) if tensor.is_contiguous()
                          else tensor[self._torch.unravel_index(offsets, tensor.shape)])
            values.append(sample.double() if p.dtype == self._torch.float64 else sample.float())
        return self._torch.cat(values)

    @property
    def learned_layers(self):
        """Local module names inferred from the completed observation window."""
        return self._learned_layers

    def save_reference(self, path):
        """Write active parameter names and shapes from a completed healthy learning window."""
        if self._step_running:
            raise ValueError("Finish the current optimizer step before saving a reference")
        self.flush()
        if self._expecting or self._window is not None or self._pending or self._deferred:
            raise ValueError("Finish pending training checks before saving a reference")
        if self._disabled or self._interrupted or not self._learned_parameters or any(self._counts.values()):
            raise ValueError("A completed learning window with active parameters and no warnings is required")
        destination = Path(path)
        temp = None
        try:
            with NamedTemporaryFile("w", dir=destination.parent, encoding="utf-8", delete=False) as file:
                temp = Path(file.name)
                json.dump({"format": 1, "parameters": self._learned_parameters}, file, indent=2, sort_keys=True)
                file.write("\n")
            temp.replace(destination)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def _learn(self):
        for name in tuple(self._candidates):
            norm = math.hypot(*(self._norms[i] or 0. for i in self._layers[name]))
            if not math.isfinite(norm) or norm == 0:
                self._candidates.remove(name)
        self._parameter_candidates = {
            i for i in self._parameter_candidates if self._norms[i]
            and math.isfinite(self._norms[i])
        }
        if self._steps == self._learn_steps:
            self._learned_layers = tuple(sorted(self._candidates))
            self._expected.update(self._learned_layers)
            for name in self._learned_layers:
                self._required_params[name] = [self._params[i][0] for i in self._layers[name]]
                self._expected_indices[name] = tuple(i for i in self._layers[name] if i in self._parameter_candidates)
            self._learned_parameters = {self._names[i]: list(self._params[i][0].shape)
                                        for indices in self._expected_indices.values() for i in indices}
            self._parameter_candidates.clear()
            self._candidates.clear()
            self._status = None

    def _status_changed(self):
        rates = tuple(isinstance(g.get("lr"), (float, int)) and g["lr"] == 0
                      for g in self._rate_groups)
        # A detached layer still requires grad, a frozen one does not.
        activity = tuple(2 if any(p.requires_grad and p.grad is not None for p in params)
                         else int(any(p.requires_grad for p in params))
                         for params in self._required_params.values())
        unmanaged = tuple(self._params[i][0].grad is not None for i in self._unmanaged)
        presence = ()
        if self._profile == "light":
            presence = tuple(self._params[i][0].requires_grad and self._params[i][0].grad is not None
                             for indices in self._expected_indices.values() for i in indices)
        previous, self._status = self._status, (rates, activity, unmanaged, presence)
        return previous != self._status

    def _device_norms(self, gradients):
        # Keep scalar reductions on device. Never keep .grad storage across steps.
        torch = self._torch
        gradients = [g.coalesce().values() if g.layout == torch.sparse_coo else g for g in gradients]
        if any(g.layout != torch.strided for g in gradients):
            raise ValueError("Unsupported gradient layout")
        if (self._device_type == "cuda" and hasattr(torch, "_foreach_norm")
                and all(g.dtype == torch.float32 and g.is_contiguous() for g in gradients)):
            try:
                return torch._foreach_norm(gradients)
            except (TypeError, NotImplementedError):
                pass  # Some builds expose the helper without this kernel.
        return [torch.linalg.vector_norm(g, dtype=torch.float64 if g.dtype == torch.float64 else torch.float32)
                for g in gradients]

    def _gradient_norms(self, gradients):
        return self._torch.stack(self._device_norms(gradients)).tolist()

    def _expected_gradients(self):
        gradients, spans = [], []
        for name in self._required_params:
            start = len(gradients)
            active = []
            for i in self._layers[name]:
                p = self._params[i][0]
                g = p.grad
                if p.requires_grad and g is not None:
                    gradients.append(g.detach() if g.requires_grad else g)
                    active.append(i)
            spans.append((name, start, tuple(active)))
        return gradients, spans

    def _inspect_partial_gradients(self, layer, norms, step, epoch, observation):
        required = self._expected_indices.get(layer, ())
        if not required:
            return
        peaks = self._parameter_peaks
        weak = []
        found_peer = False
        for i in required:
            norm = norms.get(i)
            previous, previous_step = peaks.get(i, (0., step))
            peak = _recent_peak(previous, previous_step, step)
            if norm is None:
                weak.append((i, "partial_missing_gradients", "No gradient", None))
            elif math.isfinite(norm):
                if norm > peak:
                    peaks[i] = (norm, step)
                if norm == 0 or norm < peak * 1e-6:
                    weak.append((i, "partial_vanishing_gradients", "Zero or very small gradient", norm))
                else:
                    found_peer = True
        if not weak and not self._partial_gradient_streaks:
            return
        current = {}
        if found_peer or any(i not in required and math.isfinite(n) and n > 0 for i, n in norms.items()):
            for i, code, symptom, norm in weak:
                if self._groups[i] is None:
                    continue
                key = (i, code)
                count = self._partial_gradient_streaks.get(key, 0) + 1
                current[key] = count
                if count == 3:
                    name = self._names[i]
                    self._check(code, True, f"{symptom} for {name} at three checks while a peer has gradients.",
                                "Check detach(), requires_grad and whether this parameter is meant to train.",
                                layer=layer, parameter=name, grad_norm=norm, optimizer_member=True,
                                peer_gradient_present=True,
                                measured_step=step, recorded=(epoch, observation), dedupe=name)
        for i in required:
            for code in ("partial_missing_gradients", "partial_vanishing_gradients"):
                key = (i, code)
                if key not in current and self._partial_gradient_streaks.pop(key, None) is not None:
                    self._active.discard((code, layer, self._names[i]))
        self._partial_gradient_streaks.update(current)

    def _defer_gradients(self):
        gradients, spans = self._expected_gradients()
        if gradients:
            self._deferred.append((self._steps, self._epoch, self._observations,
                                   spans, self._device_norms(gradients)))
        self._gradient_steps += 1
        if len(self._deferred) >= self._gradient_batch_size:
            self._drain_gradients()

    def _drain_gradients(self):
        if not self._deferred:
            return
        batch, self._deferred = self._deferred, []
        values = self._torch.stack([v for _, _, _, _, row in batch for v in row]).tolist()
        offset = 0
        for step, epoch, obs, spans, row in batch:
            for name, start, active in spans:
                norms = values[offset + start:offset + start + len(active)]
                if norms:
                    self._states[name].inspect_norm(self, name, math.hypot(*norms), step, epoch, obs)
                self._inspect_partial_gradients(name, dict(zip(active, norms)), step, epoch, obs)
            offset += len(row)

    def _gradient_changed(self):
        gradients, spans = self._expected_gradients()
        if not gradients:
            return False
        norms = self._gradient_norms(gradients)
        for name, start, active in spans:
            if not active:
                continue
            norm = math.hypot(*norms[start:start + len(active)])
            state = self._states[name]
            if not math.isfinite(norm) or state.tiny(norm, self._steps) != bool(state.streaks["vanishing_gradients"]):
                return True
            state.observe_peak(norm, self._steps)
        for name, start, active in spans:
            self._inspect_partial_gradients(name, dict(zip(active, norms[start:start + len(active)])),
                                            self._steps, self._epoch, self._observations)
        return False

    def _check_memory(self):
        try:
            allocated = self._torch.cuda.memory_allocated(self._device) / (1024 ** 2)
            self._memory_checks += 1
            self._memory_peak = max(allocated, self._memory_peak or 0.)
            limit = self._memory_limit
            self._check("cuda_memory_limit", allocated >= limit,
                        f"PyTorch allocations reached {allocated:.1f} MiB (budget {limit:g} MiB).",
                        "Check retained tensors and batch size. Compare memory across equivalent batches.",
                        allocated_mib=allocated, limit_mib=limit)
        except Exception as error:
            self._memory_limit = None
            self._check("cuda_memory_error", True, f"Memory checks stopped ({type(error).__name__}).",
                        "Verify CUDA allocator support. Other checks remain enabled.")

    def _pre(self, optimizer, args, kwargs):
        self._step_running = True
        positional = "closure" not in kwargs and len(args) > 1
        closure = args[1] if positional else kwargs.get("closure")
        if not callable(closure) or self._disabled:
            self._prepare_step()
            return None

        # Eager optimizers such as SGD and AdamW may execute backward inside
        # the closure. Read gradients after it returns, before weights move.
        prepared = False

        def prepare_after_closure(*closure_args, **closure_kwargs):
            nonlocal prepared
            result = closure(*closure_args, **closure_kwargs)
            if prepared:
                self._disable(ValueError("Optimizer evaluated the step closure more than once"))
            else:
                self._prepare_step()
                prepared = True
            return result

        if positional:
            return (args[0], prepare_after_closure, *args[2:]), kwargs
        return args, {**kwargs, "closure": prepare_after_closure}

    def _prepare_step(self):
        self._steps += 1
        if self._memory_limit is not None:
            self._check_memory()
        if self._window is not None:
            self._window["at_update"] = self._observations - self._window["start"]
        self._expecting = False
        self._before = None
        if self._disabled:
            return
        try:
            changed = self._auto and self._status_changed()
            if self._profile != "deep" and self._steps > self._learn_steps and self._steps < self._next and not changed:
                if not self._auto or not self._required_params:
                    return
                if self._profile == "light" and self._steps < self._next_gradient:
                    return
                if self._gradient_batch_size > 1:
                    self._defer_gradients()
                    return
                if not self._gradient_changed():
                    self._gradient_steps += 1
                    self._schedule_gradient_check()
                    return
            # Process buffered steps in order before a synchronous weight check.
            if self._deferred:
                self._drain_gradients()
            if self._steps >= self._regular:
                n = self._interval
                if n == 1 or self._profile == "deep" or (self._auto and self._steps < 16):
                    self._regular = self._steps + 1
                else:
                    # Reserve the next regular sample even during follow-ups.
                    block_end = ((self._steps - 1) // n + 1) * n
                    self._regular = block_end + 1 + self._rng.randrange(n)
            self._next = self._regular
            self._inspect_gradients()
        except Exception as error:
            self._disable(error)

    def _schedule_gradient_check(self):
        if self._profile == "light":
            suspect = bool(self._partial_gradient_streaks) or any(
                state.streaks["vanishing_gradients"] for state in self._states.values()
            )
            self._next_gradient = self._steps + (1 if suspect else 8)

    def _block_offsets(self, index):
        """Rotate blocks on suspect tensors; include likely active gradient coordinates."""
        torch = self._torch
        parameter, _ = self._params[index]
        grad = parameter.grad.detach()
        steps = self._block_checks.get(index, 0)
        size = parameter.numel()
        start = (steps % ((size + _WEIGHT_BLOCK - 1) // _WEIGHT_BLOCK)) * _WEIGHT_BLOCK
        block = torch.arange(start, min(size, start + _WEIGHT_BLOCK), device=parameter.device)
        if grad.layout == torch.sparse_coo and grad.ndim == 2 and grad.sparse_dim() == 1:
            grad = grad.coalesce()
            values = grad.values().reshape(-1)
            if values.numel():
                anchors = torch.stack((values.argmax(), values.argmin()))
                width = grad.size(1)
                anchors = grad.indices()[0].index_select(0, anchors // width) * width + anchors % width
                block = torch.cat((block, anchors))
        elif grad.layout == torch.strided and grad.is_contiguous():
            flat = grad.view(-1)
            block = torch.cat((block, torch.stack((flat.argmax(), flat.argmin()))))
        return block

    def _verification_plan(self):
        """Share the expanded budget across suspects without favoring parameter order."""
        candidates = sorted(i for i in self._verify_weights
                            if self._norms[i] is not None and 0 < self._norms[i] < math.inf)
        if not candidates:
            return set(), None
        start = bisect_left(candidates, self._verification_cursor) % len(candidates)
        order = candidates[start:] + candidates[:start]
        self._verification_cursor = order[0] + 1
        exact = set()
        block = None
        budget = _WEIGHT_VERIFY_BUDGET
        for i in order:
            size = self._params[i][0].numel()
            if size <= budget:
                exact.add(i)
                budget -= size
            elif block is None and budget >= _WEIGHT_BLOCK + 2:
                block = i
                budget -= _WEIGHT_BLOCK + 2
        return exact, block

    def _inspect_gradients(self):
        self._samples += 1
        self._norms = [None] * len(self._params)
        gradients = [(i, p.grad.detach()) for i, (p, _) in enumerate(self._params)
                     if p.requires_grad and p.grad is not None]
        self._no_gradients = not gradients
        if gradients:
            norms = self._gradient_norms([g for _, g in gradients])
            for (index, _), norm in zip(gradients, norms):
                self._norms[index] = norm
            total = math.hypot(*norms)
            if math.isfinite(total) and total > 0:
                if self._last_norm is not None:
                    self._check("gradient_spike", total >= 100 * self._last_norm and total >= 10,
                                f"Sampled gradient norm jumped from {self._last_norm:.5g} to {total:.5g}.",
                                "Inspect the batch, learning rate and gradient clipping.")
                self._last_norm = total
        if self._required_params:
            self._gradient_steps += 1
        exact, block = self._verification_plan()
        self._step_offsets = []
        self._current_blocks.clear()
        for i, (p, offsets) in enumerate(self._params):
            if i == block:
                self._step_offsets.append(self._block_offsets(i))
                self._current_blocks.add(i)
                self._weight_block_checks += 1
            elif i in exact:
                self._step_offsets.append(None)
                self._expanded_checks += 1
            elif p.numel() == offsets.numel():
                self._step_offsets.append(offsets)
            else:
                bank = self._offset_banks[i]
                self._step_offsets.append(bank[(self._samples - 1) % bank.size(0)])
        self._before = self._snapshot()

    def _post(self, optimizer, args, kwargs):
        before, self._before = self._before, None
        if before is None:
            self._step_running = False
            return
        try:
            after = self._snapshot()
            sizes = [p.numel() if offsets is None else offsets.numel()
                     for (p, _), offsets in zip(self._params, self._step_offsets)]
            finite, changed = after.isfinite(), after != before
            if self._current_blocks or any(offsets is None for offsets in self._step_offsets):
                # Reduce large verification samples on-device before transferring counts.
                pairs = zip(finite.split(sizes), changed.split(sizes))
                stats = [value for ok, diff in pairs for value in (ok.all().long(), diff.sum())]
                values = self._torch.stack(stats).tolist()
                counts = [(bool(values[2 * i]), values[2 * i + 1], size) for i, size in enumerate(sizes)]
            else:
                finite, changed = self._torch.stack([finite, changed]).tolist()
                counts = []
                start = 0
                for size in sizes:
                    end = start + size
                    counts.append((all(finite[start:end]), sum(changed[start:end]), size))
                    start = end
            previous_verify = self._verify_weights
            self._verify_weights = {
                i for i, (ok, updates, _) in enumerate(counts)
                if self._groups[i] is not None and ok and not updates
                and self._norms[i] is not None and 0 < self._norms[i] < math.inf
                and self._params[i][0].numel() > 32
                and float(self._groups[i]["lr"]) != 0
            }
            self._unverified_checks += sum(
                1 for i, (ok, updates, size) in enumerate(counts)
                if ok and not updates and size < self._params[i][0].numel()
                and self._norms[i] is not None and 0 < self._norms[i] < math.inf
            )
            for layer, indices in self._layers.items():
                self._states[layer].inspect(self, layer, indices, counts)
                if layer in self._expected_indices:
                    norms = {i: self._norms[i] for i in indices if self._norms[i] is not None}
                    self._inspect_partial_gradients(layer, norms, self._steps, self._epoch, self._observations)
            pending_block = self._check_large_samples(previous_verify)
            if self._steps <= self._learn_steps:
                self._learn()
            self._schedule_gradient_check()
            self._max_gap = max(self._max_gap, self._steps - (self._last_sample or 0) - 1)
            self._last_sample = self._steps
            # Verify potential faults immediately, then return to the block schedule.
            if pending_block or self._verify_weights - previous_verify or any(state.pending for state in self._states.values()):
                self._next = self._steps + 1
        except Exception as error:
            self._disable(error)
        finally:
            self._step_running = False

    def _check_large_samples(self, previous_verify):
        for i in previous_verify - self._verify_weights:
            if self._block_checks.pop(i, None) is not None:
                name = self._names[i]
                layer = name.rpartition(".")[0] or "<root>"
                self._check("suspected_weight_stall", False, "", "", layer=layer, dedupe=name)

        pending = False
        for i in self._current_blocks & self._verify_weights:
            checks = self._block_checks.get(i, 0) + 1
            self._block_checks[i] = checks
            if checks < 3:
                pending = True
                continue
            name = self._names[i]
            layer = name.rpartition(".")[0] or "<root>"
            if i in self._states[layer].exact_checks:
                # The full comparisons give this parameter stronger evidence.
                continue
            total = self._params[i][0].numel()
            covered = min(checks * _WEIGHT_BLOCK, total)
            self._check("suspected_weight_stall", True,
                        f"No sampled weight change for {name} across {checks} block checks "
                        f"({covered / total:.1%} of positions covered across steps).",
                        "Check whether updates are localized. Compare this parameter on the same step before and after the optimizer.",
                        layer=layer, parameter=name, dedupe=name, weight_evidence="blocks_across_steps",
                        checked_values=covered, parameter_values=total)
        return pending

    def _disable(self, error):
        self._check("monitor_error", True, f"Optimizer checks disabled ({type(error).__name__}).",
                    "Use a standard eager optimizer with dense gradients and fixed parameter groups.")
        # PyTorch is iterating the hooks. Only remove them during close().
        self._disabled = True
        self._deferred.clear()
        self._before = None
        self._expecting = False

    def feedback(self):
        """Return aggregate diagnostics for manual review. Never sends data."""
        from . import __version__

        gap = max(self._max_gap, self._steps - (self._last_sample or 0))
        if self._disabled:
            status = "disabled"
            hint = "Optimizer checks stopped. Inspect the monitor_error warning."
        elif self._last_sample is None:
            status = "no_steps"
            hint = "No completed optimizer checks. Verify step() runs on the watched optimizer."
        elif gap:
            status = "sampled"
            hint = "Short faults can fall between checks. Replay with every_n_steps=1."
        else:
            status = "every_step"
            hint = "Each step had a weight check. Samples can expand to a full parameter comparison."
        if self._learn_steps and self._steps < self._learn_steps:
            hint += " Learning window incomplete."
        elif self._learn_steps:
            hint += " Verify learned_layers against a healthy run. Inactive layers at startup can be missed."
        elif not self._expected:
            hint += " Use expected_layers to check for frozen or disconnected layers."
        if self._profile == "light":
            hint += " Stable stretches use gradient samples. Brief numerical changes can be missed."
        return dict(sdk=__version__, torch=str(self._torch.__version__).split("+")[0],
                    device=self._device_type, profile=self._profile, reference=self._reference_mode, interval="auto" if self._auto else self._interval,
                    gradient_batch_size=self._gradient_batch_size, pending_gradient_steps=len(self._deferred),
                    learn_steps=self._learn_steps, learned_layers=len(self._learned_layers),
                    block_weight_checks=self._weight_block_checks,
                    expanded_weight_checks=self._expanded_checks, unverified_weight_checks=self._unverified_checks,
                    expected_layers=len(self._expected), expected_gradient_checks=self._gradient_steps,
                    optimizer_steps=self._steps,
                    sampled_steps=self._samples, last_sampled_step=self._last_sample,
                    max_unchecked_steps=gap, optimizer_coverage=status, guidance=hint,
                    amp_checks=self._amp_checks, amp_skips=self._amp_skips,
                    forward_checks=self._forward_checks, reset_checks=self._reset_checks,
                    memory_checks=self._memory_checks,
                    losses_checked=self._observations - len(self._pending),
                    pending_losses=len(self._pending), alerts=dict(self._counts))

    def report(self):
        """Format a local report. Latest alert details can contain private layer names."""
        info = self.feedback()
        lines = ["ModelDoctor training report",
                 f"Optimizer calls: {info['optimizer_steps']} | Weight checks: {info['sampled_steps']}",
                 f"Profile: {info['profile']} | Expected layers: {info['expected_layers']} | "
                 f"Gradient checks: {info['expected_gradient_checks']}",
                 f"Loss checks: {info['losses_checked']} | Forward checks: {info['forward_checks']}",
                 f"Reset checks: {info['reset_checks']} | AMP checks: {info['amp_checks']} | "
                 f"CUDA allocation checks: {info['memory_checks']}"]
        if info["pending_losses"] or info["pending_gradient_steps"]:
            lines.append("Some measurements are buffered. Use flush() or close() to process them.")
        if info["unverified_weight_checks"]:
            lines.append(f"Weight samples without conclusive movement evidence: {info['unverified_weight_checks']}")
        if self._last_alert is None:
            lines.append("No warnings in the checks performed.")
        else:
            alert = self._last_alert
            where = alert.get("parameter") or alert["layer"]
            step = alert.get("step") or alert.get("next_step")
            position = f" at step {step}" if step is not None else f" at loss observation {alert['observation']}"
            lines.append("Warnings: " + ", ".join(f"{key} ({n})" for key, n in sorted(info["alerts"].items())))
            lines.append(f"Latest{position}" + (f" in {where}." if where else ".") + f" {alert['message']}")
            lines.append(f"Suggested check: {alert['check']}")
            if alert.get("ranked_checks"):
                lines.append("Checks in order of relevance:")
                lines.extend(f"  {n}. {check}" for n, check in enumerate(alert["ranked_checks"], 1))
        lines.append(info["guidance"])
        return "\n".join(lines)

    def summary(self):
        """Return bounded, JSON-safe counters and the latest notification."""
        return {"peak_observed_cuda_mib": self._memory_peak,
                "optimizer_steps": self._steps, "sampled_steps": self._samples,
                "last_sampled_step": self._last_sample,
                "loss_observations": self._observations, "alerts": dict(self._counts),
                "last_alert": deepcopy(self._last_alert)}

    def close(self):
        if not self._closed:
            self._closed = True
            for handle in self._hooks:
                handle.remove()
            self._hooks.clear()
            self.flush()
            self._params.clear()
            self._offset_banks.clear()
            self._step_offsets.clear()
            self._groups.clear()
            self._rate_groups.clear()
            self._required_params.clear()
            self._before = None
            self._finish_window()
            self._check_expected()
            if self._print_report:
                try:
                    print(self.report(), file=sys.stderr)
                except (OSError, ValueError):
                    pass
        return self.summary()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self._interrupted = True
            self._window = None
            self._expecting = False
        self.close()


class LayerState:
    """Track one module across sampled updates, independently of other branches."""

    def __init__(self):
        self.last_update = None
        self.peak = 0.
        self.peak_step = 0
        self.streaks = Counter()
        self.pending = False
        self.partial_zero = Counter()
        self.exact_checks = {}

    def peak_at(self, step):
        return _recent_peak(self.peak, self.peak_step, step)

    def tiny(self, norm, step):
        return norm == 0 or norm < self.peak_at(step) * 1e-6

    def observe_peak(self, norm, step):
        if norm > self.peak_at(step):
            self.peak, self.peak_step = norm, step

    def inspect_norm(self, monitor, layer, norm, step, epoch, observation):
        """Replay a gradient-only check without inventing a weight measurement."""
        good = math.isfinite(norm)
        tiny = good and self.tiny(norm, step)
        key = "vanishing_gradients"
        self.streaks[key] = self.streaks[key] + 1 if tiny else 0
        if good:
            self.observe_peak(norm, step)
        if (good and not tiny and (key, layer) not in monitor._active
                and ("non_finite_grad_norm", layer) not in monitor._active):
            return
        details = dict(layer=layer, measured_step=step, recorded=(epoch, observation),
                       gradients_present=True, grad_norm=norm if good else None,
                       last_update_step=self.last_update, sampled_values=0, update_fraction=None)
        monitor._check("non_finite_grad_norm", not good, "Non-finite gradient norm.",
                       "Inspect the backward pass, loss scaling and this layer's inputs.", **details)
        monitor._check(key, self.streaks[key] >= 3,
                       "Gradients were zero or very small relative to this layer's recent peak at three steps.",
                       "Inspect activation saturation, masking and loss scaling.", **details)

    def inspect(self, monitor, layer, indices, counts):
        self.pending = False
        step = monitor._steps
        required = layer in monitor._expected
        trainable = [i for i in indices if monitor._params[i][0].requires_grad]
        active = [i for i in trainable if monitor._norms[i] is not None]
        missing = [i for i in trainable if monitor._groups[i] is None and (i in monitor._expected_indices.get(layer, ()) or i in active)]
        norm = math.hypot(*(monitor._norms[i] for i in active))
        good = math.isfinite(norm)
        finite = all(counts[i][0] for i in indices)
        changes = sum(counts[i][1] for i in indices)
        size = sum(counts[i][2] for i in indices)
        previous = self.last_update
        if changes and finite:
            self.last_update = step

        def alert(code, condition, message, check, *, repeats=1, **extra):
            self.streaks[code] = self.streaks[code] + 1 if condition else 0
            if 0 < self.streaks[code] < repeats:
                self.pending = True
            monitor._check(code, self.streaks[code] >= repeats, message, check, layer=layer,
                           gradients_present=bool(active), grad_norm=norm if active and good else None,
                           sampled_values=size, update_fraction=changes / size,
                           last_update_step=previous, **extra)

        alert("non_finite_grad_norm", not good, "Non-finite gradient norm.",
              "Inspect the backward pass, loss scaling and this layer's inputs.")
        alert("non_finite_weights", good and not finite, "Non-finite sampled weights.",
              "Check initialization, update size and optimizer state.")
        ok = good and finite
        alert("frozen_layer", ok and required and not trainable, "Expected layer is frozen.",
              "Verify requires_grad before constructing the optimizer.")
        names = [monitor._names[i] for i in missing]
        alert("missing_optimizer_params", ok and missing,
              "Parameters outside this optimizer: " + ", ".join(names),
              "Check parameter groups or exclude layers trained by a different optimizer.",
              parameters=names)
        eligible = ok and bool(trainable) and not missing
        alert("missing_gradients", eligible and not active and (required or monitor._no_gradients),
              "No gradients at three sampled steps.",
              "Check detach(), backward() and zero_grad() ordering.", repeats=3)
        tiny = eligible and required and bool(active) and self.tiny(norm, step)
        alert("vanishing_gradients", tiny,
              "Gradients were zero or very small relative to this layer's recent peak at three sampled steps.",
              "Inspect activation saturation, masking and loss scaling.", repeats=3)
        if ok:
            self.observe_peak(norm, step)
        stalled = eligible and norm > 0 and not changes
        zero = stalled and all(float(monitor._groups[i]["lr"]) == 0 for i in active)
        # A configured zero rate is useful evidence even if every peer is stalled.
        blocked = {i for i in active if monitor._groups[i] is not None and counts[i][0]
                   and not counts[i][1] and 0 < monitor._norms[i] < math.inf
                   and float(monitor._groups[i]["lr"]) == 0}
        self.partial_zero = Counter({i: self.partial_zero[i] + 1 for i in blocked})
        self.pending |= any(n < 3 for n in self.partial_zero.values())
        affected = [monitor._names[i] for i in indices if self.partial_zero[i] >= 3]
        # Keep the existing single layer warning when every active group is at zero.
        alert("partial_zero_lr", bool(affected) and not zero,
              "Learning rate zero with nonzero gradients and no sampled change for three checks: "
              + ", ".join(affected),
              "Check these parameters' optimizer groups and scheduler. Confirm any intentional freeze.",
              parameters=affected, zero_learning_rate=True)
        # Retain exact observations even when a different parameter is verified
        # on the following step. Observed movement or ineligible gradients reset them.
        candidates = set()
        for i in active:
            if eligible and not counts[i][1]:
                peak, previous_step = monitor._parameter_peaks.get(i, (0., step))
                recent = _recent_peak(peak, previous_step, step)
                if monitor._norms[i] >= max(1e-12, recent * 1e-6) and float(monitor._groups[i]["lr"]) > 0:
                    candidates.add(i)
        history = {}
        for i in sorted(candidates):
            checks = self.exact_checks.get(i, ())
            if counts[i][2] == monitor._params[i][0].numel():
                checks = (*checks[-2:], step)
            if checks:
                history[i] = checks
        self.exact_checks = history
        exact = {i: steps for i, steps in history.items() if len(steps) == 3}
        evidence = {monitor._names[i]: list(steps) for i, steps in exact.items()}
        waiting = any(i not in exact and monitor._params[i][0].numel() <= _WEIGHT_VERIFY_BUDGET
                      for i in candidates)
        self.pending |= waiting
        full_stall = not tiny and bool(active) and len(active) == len(exact)
        # A peer's next verification can still be pending. Preserve an
        # active finding while the confirmed parameter remains unchanged.
        already_partial = ("partial_unchanged_weights", layer) in monitor._active
        partial = bool(exact) and not full_stall and (changes or not waiting or already_partial)
        alert("partial_unchanged_weights", partial,
              "No weight change in three exhaustive checks: " + ", ".join(evidence),
              "Check optimizer updates, intentional masking and update precision.",
              parameters=list(evidence), evidence_steps=evidence, weight_evidence="complete")
        self.streaks["zero_lr"] = self.streaks["zero_lr"] + 1 if zero else 0
        zero_lr = self.streaks["zero_lr"] >= 3
        last = f"Last observed change at step {previous}." if previous else "No earlier change observed."
        # A tiny gradient can round an update to zero. Prefer that finding
        # unless a measured zero learning rate gives an independent clue.
        simultaneous = len(set(exact.values())) == 1
        if zero_lr:
            sampled_all = all(counts[i][2] == monitor._params[i][0].numel() for i in active)
            weight_evidence = "complete" if sampled_all else "sample_and_rate"
            description = "Nonzero gradients and no sampled weight change at three checks with zero learning rate. "
        else:
            weight_evidence = "complete" if simultaneous else "complete_on_separate_steps"
            description = "No weight change in three exhaustive checks of each active parameter. "
            if not simultaneous:
                description += "Parameters were checked on different steps. "
        alert("unchanged_weights", full_stall or zero_lr,
              description + last,
              "Check the scheduler and this group's learning rate." if zero_lr else
              "Inspect learning rate, parameter groups and update precision.",
              zero_learning_rate=zero_lr, weight_evidence=weight_evidence, evidence_steps=evidence)
        self.pending |= 0 < self.streaks["zero_lr"] < 3
