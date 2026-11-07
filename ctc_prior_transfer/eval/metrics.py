"""Scoring-recognizer adapter and paired bootstrap utilities."""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Mapping, Sequence

import numpy as np


def paired_bootstrap(left_correct: Sequence[bool], right_correct: Sequence[bool],
                     seed: int = 1234, resamples: int = 10000) -> Dict[str, float]:
    left = np.asarray(left_correct, dtype=np.float64)
    right = np.asarray(right_correct, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("paired inputs must be equal-length 1D arrays")
    n = left.size
    if not n:
        return {"N": 0, "delta_pp": float("nan"), "ci95_lower_pp": float("nan"), "ci95_upper_pp": float("nan")}
    diff = left - right
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 100):
        batch = min(100, resamples - start)
        indices = rng.integers(0, n, size=(batch, n))
        values[start:start + batch] = diff[indices].mean(axis=1)
    return {"N": int(n), "delta_pp": float(diff.mean() * 100),
            "ci95_lower_pp": float(np.percentile(values, 2.5) * 100),
            "ci95_upper_pp": float(np.percentile(values, 97.5) * 100)}


def accuracy_ci(correct: Sequence[bool], seed: int = 1234,
                resamples: int = 10000) -> Dict[str, float]:
    values = np.asarray(correct, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("correct must be a 1D sequence")
    if not values.size:
        return {"N": 0, "correct": 0, "accuracy_percent": float("nan"),
                "ci95_lower_percent": float("nan"), "ci95_upper_percent": float("nan")}
    paired = paired_bootstrap(values, np.zeros_like(values), seed, resamples)
    return {"N": paired["N"], "correct": int(values.sum()),
            "accuracy_percent": float(values.mean() * 100),
            "ci95_lower_percent": paired["ci95_lower_pp"],
            "ci95_upper_percent": paired["ci95_upper_pp"]}


def score_conditions(images: Sequence, labels: Sequence[str],
                     conditions: Mapping[str, Sequence],
                     recognizers: Mapping[str, Callable]) -> Dict[str, Dict[str, list]]:
    """Call each supplied scorer for each condition; model code stays external."""
    if len(images) != len(labels):
        raise ValueError("image and label counts differ")
    output: Dict[str, Dict[str, list]] = {}
    for condition, batch in conditions.items():
        if len(batch) != len(images):
            raise ValueError("condition image count differs: " + condition)
        output[condition] = {}
        for name, recognizer in recognizers.items():
            output[condition][name] = list(recognizer(batch))
            if len(output[condition][name]) != len(labels):
                raise RuntimeError("recognizer output count differs: " + name)
    return output
