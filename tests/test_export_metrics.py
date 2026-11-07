import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_tables as exporter


class EmptyPredictionExportTests(unittest.TestCase):
    def test_empty_label_and_empty_prediction_are_correct(self):
        rows = [{"index": "0", "gt": "", "pred": ""}]
        stats = exporter.accuracy(rows, "pred")
        self.assertEqual(stats["N"], 1)
        self.assertEqual(stats["correct"], 1)

    def test_empty_prediction_for_nonempty_label_is_wrong_and_included_in_n(self):
        rows = [
            {"index": "0", "gt": "abc", "pred": ""},
            {"index": "1", "gt": "ABC", "pred": "a-bc!"},
        ]
        stats = exporter.accuracy(rows, "pred")
        self.assertEqual(stats["N"], 2)
        self.assertEqual(stats["correct"], 1)

    def test_paired_difference_keeps_empty_prediction_in_pair(self):
        left = [{"index": "0", "gt": "abc", "pred": ""}]
        right = [{"index": "0", "gt": "abc", "pred": "abc"}]
        stats = exporter.paired(left, "pred", right, "pred")
        self.assertEqual(stats["paired_N"], 1)
        self.assertEqual(stats["delta_pp"], -100.0)


if __name__ == "__main__":
    unittest.main()
