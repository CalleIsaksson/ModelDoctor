"""Collect a small PyTorch model summary before training."""


MODEL_CONTEXT = "modeldoctor_model_context"


def model_context(model, optimizer):
    """Return config metadata for comparing model capacity and regularization."""
    from torch import nn

    dropout = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
    modules = tuple(model.modules())
    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "parameterized_modules": sum(any(True for _ in module.parameters(recurse=False)) for module in modules),
        "dropout_max": max((module.p for module in modules if isinstance(module, dropout)), default=0.),
        "weight_decay_max": max((group.get("weight_decay", 0.) for group in optimizer.param_groups), default=0.),
    }
