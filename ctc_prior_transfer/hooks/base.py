"""Keyed prompt replacement shared by model-specific hook adapters."""
from __future__ import annotations

from typing import Callable, Mapping, Sequence, Tuple

import numpy as np

from ..align import CLASS_COUNT, FRAME_COUNT


class KeyedPromptProvider:
    def __init__(self, prompts: np.ndarray, keys: Sequence[Tuple[str, int]]):
        prompts = np.asarray(prompts, dtype=np.float32)
        if prompts.shape != (len(keys), FRAME_COUNT, CLASS_COUNT):
            raise ValueError("prompt shape and keys disagree")
        self.prompts = prompts
        self.position = {(str(subset), int(index)): i for i, (subset, index) in enumerate(keys)}
        if len(self.position) != len(keys):
            raise ValueError("duplicate prompt key")

    def batch(self, keys: Sequence[Tuple[str, int]]) -> np.ndarray:
        try:
            indices = [self.position[(str(subset), int(index))] for subset, index in keys]
        except KeyError as error:
            raise KeyError("no saved prompt for batch key %r" % (error.args[0],))
        return self.prompts[indices]


def to_device(provider: KeyedPromptProvider, keys: Sequence[Tuple[str, int]],
              converter: Callable[[np.ndarray], object]) -> object:
    return converter(provider.batch(keys))
