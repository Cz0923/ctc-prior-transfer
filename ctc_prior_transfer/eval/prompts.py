"""Load saved prompt arrays with explicit row-key validation."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from ..align import CLASS_COUNT, FRAME_COUNT


def validate_prompt_array(array: np.ndarray, expected_rows: int = None) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[1:] != (FRAME_COUNT, CLASS_COUNT):
        raise ValueError("expected [N, 26, 37] prompt array")
    if expected_rows is not None and len(array) != expected_rows:
        raise ValueError("prompt row count does not match row keys")
    if not np.all(np.isfinite(array)):
        raise ValueError("prompt array contains non-finite values")
    if not np.allclose(array.sum(axis=2), 1.0, atol=1e-5):
        raise ValueError("each prompt frame must sum to one")
    return array


def require_same_keys(saved: Sequence[Tuple[str, int]], requested: Sequence[Tuple[str, int]]) -> None:
    saved_keys = [(str(a), int(b)) for a, b in saved]
    requested_keys = [(str(a), int(b)) for a, b in requested]
    if saved_keys != requested_keys:
        raise ValueError("prompt rows and dataset row keys differ in content or order")
