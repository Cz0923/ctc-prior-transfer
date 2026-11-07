"""Strong baselines: substitution (A) and edit-distance matching (B)."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .align import ALPHABET, FRAME_COUNT, ctc_decode, normalize


def _runs(labels: Sequence[int]) -> List[List[int]]:
    out: List[List[int]] = []
    t = 0
    while t < FRAME_COUNT:
        char_id = int(labels[t])
        if char_id == 0:
            t += 1
            continue
        end = t + 1
        while end < FRAME_COUNT and int(labels[end]) == char_id:
            end += 1
        out.append([t, end, char_id])
        t = end
    return out


def _onehot(labels: Sequence[int]) -> np.ndarray:
    out = np.zeros((FRAME_COUNT, 37), np.float32)
    out[np.arange(FRAME_COUNT), np.asarray(labels, dtype=np.int64)] = 1.0
    return out


def _fix_repeats(labels: np.ndarray, target: str,
                 spans: List[Optional[List[int]]]) -> Optional[np.ndarray]:
    labels = labels.copy()
    spans = [None if span is None else [int(span[0]), int(span[1])] for span in spans]
    for i in range(len(target) - 1):
        if target[i] != target[i + 1]:
            continue
        left, right = spans[i], spans[i + 1]
        if left is None or right is None:
            return None
        gap = right[0] - left[1]
        if gap >= 1:
            continue
        if gap != 0:
            return None
        if left[1] - left[0] >= 2:
            labels[left[1] - 1] = 0
            left[1] -= 1
        elif right[1] - right[0] >= 2:
            labels[right[0]] = 0
            right[0] += 1
        else:
            return None
    if ctc_decode(labels) != target:
        return None
    for i in range(len(target) - 1):
        if target[i] == target[i + 1] and spans[i + 1][0] - spans[i][1] < 1:
            return None
    return labels


def make_A(native_path: Sequence[int], source_text: str,
           target_text: str) -> Tuple[Optional[np.ndarray], str]:
    """Replace native character runs in place (baseline A, substitution)."""
    source_text, target_text = normalize(source_text), normalize(target_text)
    if len(source_text) != len(target_text):
        return None, "length_mismatch"
    runs = _runs(native_path)
    if len(runs) != len(source_text):
        return None, "native_run_count_mismatch"
    labels = np.asarray(native_path, dtype=np.int64).copy()
    spans = []
    for (start, end, _), char in zip(runs, target_text):
        labels[start:end] = ALPHABET.index(char) + 1
        spans.append([start, end])
    out = _fix_repeats(labels, target_text, spans)
    if out is None or ctc_decode(out) != target_text:
        return None, "illegal_after_replacement"
    return _onehot(out), "ok"


def edit_ops(source_text: str, target_text: str) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Levenshtein backtrace; tie order is diagonal, delete, insert."""
    n, m = len(source_text), len(target_text)
    cost = np.zeros((n + 1, m + 1), np.int32)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(
                cost[i - 1, j - 1] + (source_text[i - 1] != target_text[j - 1]),
                cost[i - 1, j] + 1,
                cost[i, j - 1] + 1,
            )
    ops = []
    i, j = n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (source_text[i - 1] != target_text[j - 1]):
            ops.append(("D", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            ops.append(("X", i - 1, None))
            i -= 1
        elif j and cost[i, j] == cost[i, j - 1] + 1:
            ops.append(("I", None, j - 1))
            j -= 1
        else:
            raise RuntimeError("edit-distance backtrack failed")
    return ops[::-1]


def make_B(native_path: Sequence[int], source_text: str,
           target_text: str) -> Tuple[Optional[np.ndarray], str]:
    """Map target characters onto native CTC runs (baseline B, edit-distance matching)."""
    source_text, target_text = normalize(source_text), normalize(target_text)
    runs = _runs(native_path)
    if len(runs) != len(source_text):
        return None, "native_run_count_mismatch"
    mapping = [None] * len(target_text)
    for op, source_index, target_index in edit_ops(source_text, target_text):
        if op == "D":
            mapping[target_index] = source_index
    labels = np.zeros(FRAME_COUNT, np.int64)
    spans: List[Optional[List[int]]] = [None] * len(target_text)
    for target_index, source_index in enumerate(mapping):
        if source_index is not None:
            start, end, _ = runs[source_index]
            labels[start:end] = ALPHABET.index(target_text[target_index]) + 1
            spans[target_index] = [start, end]
    groups = []
    j = 0
    while j < len(target_text):
        if mapping[j] is not None:
            j += 1
            continue
        start = j
        while j < len(target_text) and mapping[j] is None:
            j += 1
        groups.append((start, j))
    for start, end in groups:
        count = end - start
        left = start - 1 if start else None
        right = end if end < len(target_text) else None
        if left is not None and spans[left] is None:
            return None, "missing_left_anchor"
        if right is not None and spans[right] is None:
            return None, "missing_right_anchor"
        placed = False
        while not placed:
            gap_start = spans[left][1] if left is not None else 0
            gap_end = spans[right][0] if right is not None else FRAME_COUNT
            if gap_end < gap_start or np.any(labels[gap_start:gap_end] != 0):
                return None, "nonblank_insertion_gap"
            gap = gap_end - gap_start
            if gap >= count:
                positions = [gap_start + int(np.floor((q + 0.5) * gap / count))
                             for q in range(count)]
                candidate = list(spans)
                for index, position in zip(range(start, end), positions):
                    candidate[index] = [position, position + 1]
                okay = len(set(positions)) == count
                for index in range(max(0, start - 1), min(len(target_text) - 1, end)):
                    if target_text[index] == target_text[index + 1] and (start <= index < end or start <= index + 1 < end):
                        if candidate[index] is None or candidate[index + 1] is None or candidate[index + 1][0] - candidate[index][1] < 1:
                            okay = False
                            break
                if okay:
                    for index, position in zip(range(start, end), positions):
                        labels[position] = ALPHABET.index(target_text[index]) + 1
                        spans[index] = [position, position + 1]
                    placed = True
                    continue
            borrowed = False
            if left is not None:
                left_start, left_end = spans[left]
                if left_end - left_start > 1:
                    labels[left_end - 1] = 0
                    spans[left][1] -= 1
                    borrowed = True
            if not borrowed and right is not None:
                right_start, right_end = spans[right]
                if right_end - right_start > 1:
                    labels[right_start] = 0
                    spans[right][0] += 1
                    borrowed = True
            if not borrowed:
                return None, "insertion_gap_infeasible"
    out = _fix_repeats(labels, target_text, spans)
    if out is None or ctc_decode(out) != target_text:
        return None, "illegal_after_levenshtein"
    return _onehot(out), "ok"
