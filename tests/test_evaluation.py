import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import METRICS, score


class EvaluationTest(unittest.TestCase):
    def test_identical_arabic(self):
        text = "هذه جملة عربية"
        result = score([text], [text])
        for metric in METRICS:
            self.assertAlmostEqual(result[metric]["f"], 1.0)

    def test_empty_predictions_stay_in_denominator(self):
        text = "هذه جملة عربية"
        result = score([text, ""], [text, text])
        for metric in METRICS:
            self.assertAlmostEqual(result[metric]["f"], 0.5)

    def test_mismatched_inputs_rejected(self):
        with self.assertRaises(ValueError):
            score(["نص"], [])
