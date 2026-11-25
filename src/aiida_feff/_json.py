"""JSON-normalisation helper shared by the headless API dataclasses."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def to_json_value(value: Any) -> Any:
    """Recursively convert dataclasses, numpy values and mappings to strict JSON types.

    Non-finite floats (``NaN``, ``+/-inf``) become ``None`` because strict JSON
    has no representation for them.
    """
    result: Any
    if value is None or isinstance(value, bool | str | int):
        result = value
    elif isinstance(value, float):
        result = value if math.isfinite(value) else None
    elif isinstance(value, np.generic):
        result = to_json_value(value.item())
    elif isinstance(value, np.ndarray):
        result = [to_json_value(item) for item in value.tolist()]
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        result = {f.name: to_json_value(getattr(value, f.name)) for f in dataclasses.fields(value)}
    elif isinstance(value, Mapping):
        result = {str(k): to_json_value(v) for k, v in value.items()}
    elif isinstance(value, Sequence):
        result = [to_json_value(item) for item in value]
    else:
        result = str(value)
    return result


def to_json_dict(obj: Any) -> dict[str, Any]:
    """Convert a dataclass or mapping into a strict JSON-serialisable dict."""
    converted = to_json_value(obj)
    if not isinstance(converted, dict):
        raise TypeError(f"Expected a dataclass or mapping, got {type(obj).__name__}.")
    return converted
