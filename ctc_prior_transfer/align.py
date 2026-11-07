"""CTC forced and posterior alignment utilities.

Viterbi forced alignment of a donor string on the receiver's native CTC
posterior, the one-hot fallback, and posterior (soft) alignment.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
BLANK = 0
FRAME_COUNT = 26
CLASS_COUNT = 37


def normalize(text: str) -> str:
    return "".join(ch for ch in str(text).lower() if ch in ALPHABET)


def ctc_decode(labels: Sequence[int]) -> str:
    out: List[str] = []
    last = BLANK
    for value in labels:
        label = int(value)
        if label and label != last:
            out.append(ALPHABET[label - 1])
        last = label
    return "".join(out)


def viterbi_align(logits: np.ndarray, target: str) -> Optional[List[int]]:
    """Return expanded CTC-state indices for the best path, or None."""
    target = normalize(target)
    logits = np.asarray(logits)
    if logits.ndim != 2:
        raise ValueError("logits must have shape [time, classes]")
    time_steps, classes = logits.shape
    if classes < CLASS_COUNT:
        raise ValueError("expected blank plus 36 alphanumeric classes")
    if not target:
        return None
    repeats = sum(target[i] == target[i - 1] for i in range(1, len(target)))
    if len(target) + repeats > time_steps:
        return None
    ids = [ALPHABET.index(ch) + 1 for ch in target]
    expanded = [BLANK]
    for char_id in ids:
        expanded.extend((char_id, BLANK))
    states = len(expanded)
    negative = -1e30
    logp = logits.astype(np.float64)
    logp = logp - logp.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    dp = np.full((time_steps, states), negative, np.float64)
    back = np.full((time_steps, states), -1, np.int16)
    dp[0, 0] = logp[0, 0]
    if states > 1:
        dp[0, 1] = logp[0, expanded[1]]
    for t in range(1, time_steps):
        for s in range(states):
            options = [(dp[t - 1, s], s)]
            if s > 0:
                options.append((dp[t - 1, s - 1], s - 1))
            if s > 1 and expanded[s] != BLANK and expanded[s] != expanded[s - 2]:
                options.append((dp[t - 1, s - 2], s - 2))
            value, previous = max(options, key=lambda pair: pair[0])
            dp[t, s] = value + logp[t, expanded[s]]
            back[t, s] = previous
    finals = [states - 1]
    if states > 1:
        finals.append(states - 2)
    state = max(finals, key=lambda s: dp[-1, s])
    if not np.isfinite(dp[-1, state]) or dp[-1, state] <= negative / 2:
        return None
    path = [state]
    for t in range(time_steps - 1, 0, -1):
        state = int(back[t, state])
        if state < 0:
            return None
        path.append(state)
    path.reverse()
    if any(not any(x == 2 * i + 1 for x in path) for i in range(len(target))):
        return None
    return path


def _logsumexp(values: Sequence[float]) -> float:
    maximum = max(values)
    if not np.isfinite(maximum):
        return float(maximum)
    return float(maximum + math.log(sum(math.exp(v - maximum) for v in values)))


def ctc_posterior(logits: np.ndarray, target: str) -> Tuple[Optional[np.ndarray], bool]:
    """Compute normalized per-frame CTC state posteriors for the target."""
    target = normalize(target)
    logits = np.asarray(logits)
    if logits.ndim != 2:
        raise ValueError("logits must have shape [time, classes]")
    time_steps, classes = logits.shape
    if classes < CLASS_COUNT:
        raise ValueError("expected blank plus 36 alphanumeric classes")
    if not target:
        out = np.zeros((FRAME_COUNT, CLASS_COUNT), np.float32)
        out[:, BLANK] = 1.0
        return out, True
    repeats = sum(target[i] == target[i - 1] for i in range(1, len(target)))
    if len(target) + repeats > time_steps:
        return None, False
    ids = [ALPHABET.index(ch) + 1 for ch in target]
    expanded = [BLANK]
    for char_id in ids:
        expanded.extend((char_id, BLANK))
    states = len(expanded)
    x = logits.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    logp = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    negative = -np.inf
    alpha = np.full((time_steps, states), negative, np.float64)
    alpha[0, 0] = logp[0, 0]
    if states > 1:
        alpha[0, 1] = logp[0, expanded[1]]
    for t in range(1, time_steps):
        for s in range(states):
            prev = [alpha[t - 1, s]]
            if s > 0:
                prev.append(alpha[t - 1, s - 1])
            if s > 1 and expanded[s] != BLANK and expanded[s] != expanded[s - 2]:
                prev.append(alpha[t - 1, s - 2])
            alpha[t, s] = _logsumexp(prev) + logp[t, expanded[s]]
    beta = np.full((time_steps, states), negative, np.float64)
    beta[-1, -1] = 0.0
    if states > 1:
        beta[-1, -2] = 0.0
    for t in range(time_steps - 2, -1, -1):
        for s in range(states):
            nxt = [logp[t + 1, expanded[s]] + beta[t + 1, s]]
            if s + 1 < states:
                nxt.append(logp[t + 1, expanded[s + 1]] + beta[t + 1, s + 1])
            if (s + 2 < states and expanded[s + 2] != BLANK
                    and expanded[s + 2] != expanded[s]):
                nxt.append(logp[t + 1, expanded[s + 2]] + beta[t + 1, s + 2])
            beta[t, s] = _logsumexp(nxt)
    terminal = [alpha[-1, -1]]
    if states > 1:
        terminal.append(alpha[-1, -2])
    partition = _logsumexp(terminal)
    if not np.isfinite(partition):
        return None, False
    posterior = np.zeros((time_steps, classes), np.float64)
    for t in range(time_steps):
        for s, class_id in enumerate(expanded):
            value = alpha[t, s] + beta[t, s] - partition
            if np.isfinite(value):
                posterior[t, class_id] += math.exp(value)
    row_sums = posterior.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0) or not np.all(np.isfinite(posterior)):
        return None, False
    posterior /= row_sums
    out = np.zeros((FRAME_COUNT, CLASS_COUNT), np.float32)
    out[:, :posterior.shape[1]] = posterior.astype(np.float32)
    return out, True


def onehot_prompt(target: str, path: Optional[Sequence[int]] = None) -> np.ndarray:
    """Encode an aligned expanded-state path; None uses the uniform fallback."""
    target = normalize(target)
    out = np.zeros((FRAME_COUNT, CLASS_COUNT), np.float32)
    out[:, BLANK] = 1.0
    if not target:
        return out
    if path is None:
        if len(target) > FRAME_COUNT:
            return out
        places = [int(math.floor((i + 0.5) * FRAME_COUNT / len(target)))
                  for i in range(len(target))]
        for char, position in zip(target, places):
            out[position] = 0.0
            out[position, ALPHABET.index(char) + 1] = 1.0
    else:
        for i, char in enumerate(target):
            places = [t for t, state in enumerate(path) if int(state) == 2 * i + 1]
            if not places:
                return onehot_prompt(target, None)
            for t in places:
                out[t] = 0.0
                out[t, ALPHABET.index(char) + 1] = 1.0
    return out


def labels_from_prompt(prompt: np.ndarray) -> np.ndarray:
    prompt = np.asarray(prompt)
    if prompt.shape != (FRAME_COUNT, CLASS_COUNT):
        raise ValueError("prompt must have shape [26, 37]")
    return prompt.argmax(axis=1)
