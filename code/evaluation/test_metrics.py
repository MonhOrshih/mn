"""Standard-library tests. Run python code/evaluation/test_metrics.py."""
import math
import unittest

from verify import counts, index, metrics, threshold


class MetricChecks(unittest.TestCase):
    def test_confusion_matrix(self):
        rows = [dict(label=y, prediction=p)
                for y, p in [(0, 0), (0, 1), (1, 0), (1, 1), (1, 1)]]
        m = metrics(rows, "prediction")
        self.assertEqual(counts(rows, "prediction"), [1, 1, 1, 2])
        self.assertEqual(m["ACC"], 60)
        self.assertAlmostEqual(m["balanced_ACC"], 100 * (1/2 + 2/3) / 2)
        self.assertAlmostEqual(m["positive_F1"], 200/3)
        self.assertAlmostEqual(m["macro_F1"], 100 * (1/2 + 2/3) / 2)

    def test_all_positive_is_separate(self):
        rows = [dict(label=1, prediction=p) for p in (1, 1, 0)]
        self.assertEqual(counts(rows, "prediction"), [0, 0, 1, 2])
        with self.assertRaises(ValueError):
            metrics(rows, "prediction")

    def test_threshold_tie(self):
        rows = [dict(label=y, dice_score=s) for y, s in [(1, .9), (0, .8), (1, .7)]]
        self.assertEqual(threshold(rows, "dice"), (2, .9))
        tied = [dict(label=y, dice_score=.5) for y in (0, 1)]
        self.assertEqual(threshold(tied, "dice"), (1, math.nextafter(.5, math.inf)))

    def test_duplicate_id_within_split(self):
        rows = [dict(split=s, id="1") for s in ("montree", "mt_new")]
        self.assertEqual(len(index(rows, "split", "id")), 2)
        with self.assertRaises(ValueError):
            index(rows + [rows[0]], "split", "id")


if __name__ == "__main__":
    unittest.main()
