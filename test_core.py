import unittest

import numpy as np

from outlierlab import compare, population_stability_index


class AnomalyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.reference = rng.normal(size=(200, 3))
        self.current = np.vstack([rng.normal(size=(50, 3)), rng.normal(8, .2, size=(10, 3))])

    def test_separated_outliers_score_higher(self):
        report = compare(self.reference, self.current, labels=[0]*50+[1]*10)
        self.assertGreater(report["evaluation"]["roc_auc"], .95)
        top = {row["row"] for row in report["rows"][:10]}
        self.assertEqual(top, set(range(50, 60)))

    def test_same_seed_reproduces_results(self):
        self.assertEqual(compare(self.reference, self.current), compare(self.reference, self.current))

    def test_current_batch_does_not_change_reference_threshold(self):
        first = compare(self.reference, self.current)
        changed = compare(self.reference, np.ones((5, 3))*100)
        self.assertEqual(first["threshold"], changed["threshold"])

    def test_identical_distributions_have_zero_psi(self):
        values = np.arange(100)
        self.assertAlmostEqual(population_stability_index(values, values), 0)

    def test_shift_has_more_psi_than_identical_data(self):
        reference = np.arange(100)
        self.assertGreater(population_stability_index(reference, reference+100), 1)

    def test_constant_reference_detects_shift(self):
        self.assertGreater(population_stability_index(np.ones(30), np.ones(30)*2), 1)

    def test_nonfinite_data_is_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            current = self.current.copy()
            current[0,0] = value
            with self.assertRaises(ValueError):
                compare(self.reference, current)

    def test_invalid_shape_and_parameters(self):
        cases = [([], self.current, {}), (self.reference, [[1,2]], {}),
                 (self.reference, self.current, {"reference_tail": 0}),
                 (self.reference, self.current, {"feature_names":["x","x","z"]})]
        for left, right, options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                compare(left,right,**options)

    def test_invalid_evaluation_labels(self):
        for labels in ([0]*60, [0,1], [0]*59+[2]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                compare(self.reference,self.current,labels=labels)

    def test_constant_training_data_is_supported(self):
        report = compare(np.ones((20,2)), np.ones((3,2)))
        self.assertEqual(report["flagged"], 0)


if __name__ == "__main__":
    unittest.main()
