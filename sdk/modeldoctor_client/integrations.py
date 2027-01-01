"""Optional callback factories for single-device training frameworks."""

from .monitor import watch


class _MonitorLifecycle:
    def __init__(self, options):
        self.options = options
        self.monitor = None

    def attach(self, model, optimizer):
        self.close()
        self.monitor = watch(model, optimizer, **self.options)

    def close(self, *, interrupted=False):
        if self.monitor is not None:
            self.monitor.close(interrupted=interrupted)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close(interrupted=kind is not None)


def trainer_callback(**options):
    """Observe optimizer steps in a single-process Hugging Face Trainer."""
    from accelerate.optimizer import AcceleratedOptimizer
    from transformers import TrainerCallback

    class ModelDoctorTrainer(_MonitorLifecycle, TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
            if args.world_size != 1 or getattr(args, "torch_compile", False):
                raise ValueError("ModelDoctor's Trainer callback requires one process and an eager model")
            if isinstance(optimizer, AcceleratedOptimizer):
                optimizer = optimizer.optimizer
            self.attach(model, optimizer)

        def on_train_end(self, args, state, control, **kwargs):
            self.close()

    return ModelDoctorTrainer(options)


def lightning_callback(**options):
    """Observe optimizer steps in a single-device PyTorch Lightning Trainer."""
    from lightning.pytorch.callbacks import Callback

    class ModelDoctorLightning(_MonitorLifecycle, Callback):
        def on_fit_start(self, trainer, pl_module):
            if trainer.world_size != 1 or len(trainer.optimizers) != 1:
                raise ValueError("ModelDoctor's Lightning callback needs one process and one optimizer")
            self.attach(pl_module, trainer.optimizers[0])

        def on_fit_end(self, trainer, pl_module):
            self.close()

        def on_exception(self, trainer, pl_module, exception):
            self.close(interrupted=True)

    return ModelDoctorLightning(options)
