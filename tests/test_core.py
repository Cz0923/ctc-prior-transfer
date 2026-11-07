import unittest

import numpy as np

from ctc_prior_transfer.align import ALPHABET, ctc_decode, onehot_prompt, viterbi_align
from ctc_prior_transfer.baselines import edit_ops


class CTCAlignmentTests(unittest.TestCase):
    def test_alignment_decodes_to_input(self):
        target = "ab3"
        logits = np.full((26, 37), -8.0, np.float32)
        path = [0, 1, 1, 0, 12, 12, 0, 4, 4] + [0] * 17
        for t, state in enumerate(path):
            logits[t, state] = 8.0
        aligned = viterbi_align(logits, target)
        self.assertIsNotNone(aligned)
        prompt = onehot_prompt(target, aligned)
        self.assertEqual(ctc_decode(prompt.argmax(axis=1)), target)

    def test_repeated_adjacent_characters_require_blank(self):
        logits = np.full((26, 37), -8.0, np.float32)
        labels = [1, 1, 0, 1, 1] + [0] * 21
        for t, label in enumerate(labels):
            logits[t, label] = 8.0
        path = viterbi_align(logits, "aa")
        self.assertIsNotNone(path)
        prompt = onehot_prompt("aa", path)
        labels = prompt.argmax(axis=1)
        char_frames = np.flatnonzero(labels == ALPHABET.index("a") + 1)
        self.assertTrue(np.any(np.diff(char_frames) > 1))
        self.assertEqual(ctc_decode(labels), "aa")

    def test_unrepresentable_string_triggers_fallback(self):
        logits = np.zeros((26, 37), np.float32)
        self.assertIsNone(viterbi_align(logits, "a" * 27))
        prompt = onehot_prompt("a" * 27, None)
        self.assertTrue(np.all(prompt[:, 0] == 1.0))

    def test_edit_distance_tie_breaks_diagonal_then_delete_then_insert(self):
        self.assertEqual(edit_ops("ab", "ba"), [("D", 0, 0), ("D", 1, 1)])


if __name__ == "__main__":
    unittest.main()
