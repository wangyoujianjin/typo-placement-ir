import unittest
import numpy as np
from experiment import Index, targets, metrics, edit, rng_for, EDITS, variants


class RetrievalTest(unittest.TestCase):
    def test_linear_gain_and_ties(self):
        scores = np.array([1., 1., 0.])
        actual = metrics(scores, {0: 1, 1: 2, 2: 1})
        v = 1 / np.log2(3)
        self.assertAlmostEqual(actual[0], (1+2*v)/(2+v+.5))
        self.assertEqual(actual[1:], (2/3, 1))
        self.assertEqual(metrics(np.zeros(2), {0: 1}), (0., 0., 101))

    def test_targets(self):
        df = dict(many=20, rare=1, often=60, even=20)
        q = "many rare often even absent".split()
        self.assertEqual(targets(q, df), (2, 1))
        self.assertEqual(targets(q, df, True), (0, 1))
        self.assertIsNone(targets(["rare", "rare", "many"], df))
        self.assertIsNone(targets(["even", "many"], df))

    def test_recoverable(self):
        for op in EDITS:
            for seed in range(40):
                w = edit("letter", op, rng_for(seed))
                self.assertNotEqual(w, "letter")
                self.assertIn("letter", set(variants(w)))

    def test_index(self):
        idx = Index(["cat cat", "bat dog", "dog rat"])
        expected = np.log(1+2.5/1.5) * 4.4/3.2
        self.assertAlmostEqual(idx.bm25(["cat"])[0], expected)
        self.assertAlmostEqual(idx.bm25(["cat", "cat"])[0], 2*expected)
        np.testing.assert_allclose(idx.systems(["cat", "cat"])["Char"][0], 1)
        self.assertEqual(idx.candidates("dat")[0], "bat")
        self.assertFalse(idx.systems(["dat"])["Unique"].any())
        self.assertEqual(idx.systems(["dat"])["Freq"].argmax(), 1)
        np.testing.assert_equal(idx.systems(["dog"])["Gate"], idx.bm25(["dog"]))
        np.testing.assert_equal(idx.systems(["dat"])["Gate"], idx.systems(["dat"])["Fusion"])


if __name__ == "__main__":
    unittest.main()
