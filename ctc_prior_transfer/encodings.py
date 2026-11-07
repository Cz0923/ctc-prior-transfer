"""Comparison prompt encodings used in the controlled experiments."""
from __future__ import annotations

import math
import random
from typing import Optional, Sequence, Tuple

import numpy as np

from .align import (ALPHABET, BLANK, CLASS_COUNT, FRAME_COUNT, ctc_decode,
                    normalize, onehot_prompt)


def uniform_blank(target: str) -> np.ndarray:
    return onehot_prompt(target, None)


def uniform_zero(target: str) -> np.ndarray:
    target = normalize(target)
    out = np.zeros((FRAME_COUNT, CLASS_COUNT), np.float32)
    if target:
        for i, char in enumerate(target):
            pos = int(math.floor((i + 0.5) * FRAME_COUNT / len(target)))
            out[pos, ALPHABET.index(char) + 1] = 1.0
    return out


def equal_segments(target: str) -> Tuple[np.ndarray, bool]:
    target = normalize(target)
    out = np.zeros((FRAME_COUNT, CLASS_COUNT), np.float32)
    out[:, BLANK] = 1.0
    if not target:
        return out, False
    for i, char in enumerate(target):
        low = int(math.floor(i * FRAME_COUNT / len(target)))
        high = int(math.floor((i + 1) * FRAME_COUNT / len(target)))
        if i > 0 and target[i] == target[i - 1]:
            if low >= high:
                return onehot_prompt(target, None), True
            low += 1
        if high <= low:
            return onehot_prompt(target, None), True
        class_id = ALPHABET.index(char) + 1
        out[low:high] = 0.0
        out[low:high, class_id] = 1.0
    return out, False


def shift_right(prompt: np.ndarray, offset: int) -> Tuple[np.ndarray, bool]:
    prompt = np.asarray(prompt, dtype=np.float32)
    if prompt.shape != (FRAME_COUNT, CLASS_COUNT):
        raise ValueError("prompt must have shape [26, 37]")
    if not 0 <= offset < FRAME_COUNT:
        raise ValueError("offset outside prompt frame range")
    if np.any(prompt[FRAME_COUNT - offset:, 1:].sum(axis=1) > 1e-7) if offset else False:
        out = np.zeros_like(prompt)
        out[:, BLANK] = 1.0
        return out, False
    out = np.zeros_like(prompt)
    out[:, BLANK] = 1.0
    if offset:
        out[offset:] = prompt[:FRAME_COUNT - offset]
    return out, True


def borrow_path(target: str, source_path: Sequence[int]) -> np.ndarray:
    return onehot_prompt(target, source_path)


def _vector_groups(prompt: np.ndarray) -> list:
    active = np.asarray(prompt[:, 0] < 0.5)
    groups, current, last = [], [], None
    for t in range(FRAME_COUNT):
        if not active[t]:
            if current:
                groups.append(current)
                current, last = [], None
            continue
        vector = np.asarray(prompt[t, 1:])
        if current and np.array_equal(vector, last):
            current.append(t)
        else:
            if current:
                groups.append(current)
            current, last = [t], vector.copy()
    if current:
        groups.append(current)
    return groups


def redistribute_blanks(prompt: np.ndarray, target: str,
                        rng: Optional[random.Random] = None) -> np.ndarray:
    """Gap-shuffled encoding: preserve character run lengths; randomize blank gaps."""
    prompt = np.asarray(prompt)
    target = normalize(target)
    if ctc_decode(prompt.argmax(axis=1)) != target:
        return prompt.copy()
    groups = _vector_groups(prompt, target)
    if len(groups) != len(target):
        raise ValueError("E3 path does not have one run per target character")
    lengths = [len(group) for group in groups]
    total_blanks = FRAME_COUNT - sum(lengths)
    required = [1 if 0 < gap < len(target) and target[gap] == target[gap - 1] else 0
                for gap in range(len(target) + 1)]
    remaining = total_blanks - sum(required)
    if remaining < 0:
        raise ValueError("repeated-character gap constraints do not fit")
    generator = rng if rng is not None else random.Random(1234)
    slots = len(target) + 1
    if slots == 1:
        extra = [remaining]
    else:
        cuts = sorted(generator.sample(range(remaining + slots - 1), slots - 1))
        extra = []
        previous = -1
        for cut in cuts:
            extra.append(cut - previous - 1)
            previous = cut
        extra.append(remaining + slots - 2 - previous)
    gaps = [required[i] + extra[i] for i in range(slots)]
    out = np.zeros_like(prompt, dtype=np.float32)
    out[:, BLANK] = 1.0
    cursor = gaps[0]
    for i, (char, width) in enumerate(zip(target, lengths)):
        class_id = ALPHABET.index(char) + 1
        out[cursor:cursor + width, BLANK] = 0.0
        out[cursor:cursor + width, class_id] = 1.0
        cursor += width + gaps[i + 1]
    if cursor != FRAME_COUNT or ctc_decode(out.argmax(axis=1)) != target:
        raise RuntimeError("E9 construction failed CTC validation")
    return out
