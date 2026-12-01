"""Lightweight verification of the statistical and alignment routines."""

from itertools import combinations
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from benchmark_inputs import identity_join
from paired_statistics import bootstrap_ci, holm, macro_f1, mcnemar, permutation_test
from run_analysis import comparison_plan


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.reference = pd.DataFrame({
            "Sample_ID": ["a", "b"], "Row_Index": [7, 2], "Species": ["sp A", "sp B"],
        })
        self.fields = ("Row_Index", "Species")

    def test_join_reorders_predictions(self):
        predictions = self.reference.assign(Predicted_Label=[1, 0]).iloc[::-1]
        aligned = identity_join(self.reference, predictions, self.fields)
        self.assertEqual(aligned.Predicted_Label.tolist(), [1, 0])

    def test_equal_length_does_not_establish_pairing(self):
        with self.assertRaisesRegex(ValueError, "sets differ"):
            identity_join(self.reference, self.reference.assign(Sample_ID=["a", "c"]), self.fields)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            identity_join(self.reference, self.reference.assign(Sample_ID=["a", "a"]), self.fields)
        with self.assertRaisesRegex(ValueError, "Species"):
            identity_join(self.reference, self.reference.assign(Species=["sp B", "sp A"]), self.fields)
        with self.assertRaisesRegex(ValueError, "Row_Index"):
            identity_join(self.reference, self.reference.assign(Row_Index=[2, 7]), self.fields)

    def test_comparison_plan_is_complete(self):
        hypotheses = list(comparison_plan())
        self.assertEqual(len(hypotheses), len(set(hypotheses)))
        self.assertEqual([sum(row[0] == h for row in hypotheses) for h in ("H1", "H2", "H3")],
                         [18, 16, 8])


class StatisticsTests(unittest.TestCase):
    def test_macro_f1_keeps_unobserved_classes(self):
        truth = np.array([0, 1, 2, 1, 0, 1])
        pred = np.array([0, 1, 1, 0, 0, 1])
        weights = np.array([1, 4, 2, 3, 0, 1])
        for sample_weight in (None, weights):
            expected = f1_score(truth, pred, labels=range(4), average="macro",
                                zero_division=0, sample_weight=sample_weight)
            self.assertAlmostEqual(macro_f1(truth, pred, 4, sample_weight), expected)

    def test_exact_mcnemar(self):
        truth = np.zeros(8, dtype=int)
        a = np.array([0, 0, 0, 0, 0, 0, 1, 1])
        b = np.array([0, 1, 1, 1, 1, 1, 0, 1])
        self.assertEqual(mcnemar(truth, a, b), (1, 5, 1, 1, 0.21875))
        self.assertEqual(mcnemar(truth, a, a), (6, 0, 0, 2, 1.0))

    def test_permutation_matches_scalar_reference(self):
        truth = np.array([0, 1, 0, 1, 0, 2])
        pred_a = np.array([0, 0, 0, 1, 0, 2])
        pred_b = np.array([1, 1, 0, 1, 2, 1])

        def difference(a, b):
            return (f1_score(truth, a, labels=range(3), average="macro")
                    - f1_score(truth, b, labels=range(3), average="macro"))

        tail = 0
        rng = np.random.default_rng(42)
        for mask in rng.integers(0, 2, size=(49, len(truth))).astype(bool):
            a, b = np.where(mask, pred_b, pred_a), np.where(mask, pred_a, pred_b)
            tail += abs(difference(a, b)) >= abs(difference(pred_a, pred_b)) - 1e-12
        self.assertEqual(permutation_test(truth, pred_a, pred_b, 3, draws=49, batch=8),
                         (tail + 1) / 50)
        self.assertEqual(permutation_test(truth, pred_a, pred_a, 3, draws=19), 1.0)

    def test_stratified_paired_bootstrap_matches_scalar_reference(self):
        truth = np.array([0, 0, 1, 2, 2, 2])
        a = np.array([0, 0, 1, 2, 1, 2])
        b = np.array([0, 1, 1, 0, 2, 2])
        rng = np.random.default_rng(42)
        strata = [np.flatnonzero(truth == label) for label in range(3)]
        indices = np.column_stack([rng.choice(ix, size=(17, len(ix))) for ix in strata])
        deltas = []
        for i in indices:
            first, second = (f1_score(truth[i], pred[i], labels=range(3), average="macro")
                             for pred in (a, b))
            deltas.append(first - second)
        np.testing.assert_allclose(bootstrap_ci(truth, a, b, 3, draws=17),
                                   np.quantile(deltas, [0.025, 0.975]))
        ids = np.array([0, 0, 1, 2, 2, 2])
        expected = macro_f1(truth, a, 3) - macro_f1(truth, b, 3)
        np.testing.assert_allclose(bootstrap_ci(truth, a, b, 3, draws=17, clusters=ids),
                                   [expected, expected])

    def test_holm_preserves_order_and_monotonicity(self):
        raw = np.array([0.020, 0.005, 0.040, 0.020, 0.90])
        rejected = [0.08, 0.025, 0.08, 0.08, 0.90]
        np.testing.assert_allclose(holm(raw), rejected)
        adjusted = holm(raw)
        for left, right in combinations(np.argsort(raw), 2):
            self.assertLessEqual(adjusted[left], adjusted[right])
        self.assertEqual(len(holm([])), 0)


if __name__ == "__main__":
    unittest.main()
