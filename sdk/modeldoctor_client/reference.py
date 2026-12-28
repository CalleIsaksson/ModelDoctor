"""Read the saved parameter names and shapes for a healthy training reference."""

import json
from pathlib import Path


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


