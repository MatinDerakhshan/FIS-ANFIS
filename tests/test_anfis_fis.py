import unittest

import numpy as np
import torch

from fis_anfis.anfis_fis import _soft_clip, _split_indices, level_of, make_loss
from fis_anfis.fis_bankruptcy import BankruptcyFIS


class RiskLevelTests(unittest.TestCase):
    def test_exact_boundaries_choose_lower_risk_level(self):
        self.assertEqual(level_of(12.5), "very_low")
        self.assertEqual(level_of(37.5), "low")
        self.assertEqual(level_of(62.5), "medium")
        self.assertEqual(level_of(87.5), "high")

    def test_values_above_boundaries_choose_next_level(self):
        self.assertEqual(level_of(12.5001), "low")
        self.assertEqual(level_of(37.5001), "medium")
        self.assertEqual(level_of(62.5001), "high")
        self.assertEqual(level_of(87.5001), "critical")


class TrainingTests(unittest.TestCase):
    def test_validation_split_keeps_each_company_in_one_partition(self):
        groups = np.repeat(["a", "b", "c", "d", "e"], 4)

        train, validation = _split_indices(len(groups), groups=groups, seed=7)

        self.assertTrue(set(groups[train]).isdisjoint(set(groups[validation])))
        self.assertEqual(set(train) | set(validation), set(range(len(groups))))

    def test_missing_company_groups_disables_validation_instead_of_row_split(self):
        train, validation = _split_indices(20, seed=7)

        self.assertIsNone(validation)
        self.assertEqual(set(train), set(range(20)))

    def test_small_dataset_trains_without_validation(self):
        train, validation = _split_indices(8, groups=np.repeat(["a", "b"], 4), seed=7)

        self.assertIsNone(validation)
        self.assertEqual(set(train), set(range(8)))

    def test_weighted_binary_loss_uses_training_class_weights(self):
        loss_fn, binary = make_loss(np.array([1.0, 0.0, 0.0]))

        loss = loss_fn(torch.tensor([20.0, 20.0]), torch.tensor([0.0, 0.0]))

        self.assertTrue(binary)
        self.assertAlmostEqual(loss.item(), 0.75 * -np.log(0.8), places=5)

    def test_smooth_output_bounds_keep_gradients_outside_limits(self):
        values = torch.tensor([-1.0, 101.0], requires_grad=True)
        _soft_clip(values).sum().backward()

        self.assertTrue(torch.all(values.grad > 0).item())


class FISMonotonicityTests(unittest.TestCase):
    def test_negative_interest_expense_is_treated_as_an_expense(self):
        positive = BankruptcyFIS.ratios(1000, 200, 50, 20, 400, 0, 100, 100)
        negative = BankruptcyFIS.ratios(1000, 200, 50, 20, 400, 0, 100, -100)

        self.assertEqual(negative["COVERAGE"], 0.5)
        self.assertEqual(negative["COVERAGE"], positive["COVERAGE"])

    def test_worsening_each_financial_ratio_does_not_reduce_risk(self):
        fis = BankruptcyFIS()
        baseline = {
            "CL_TA": 0.2,
            "DTA": 0.4,
            "EBIT_TA": 0.1,
            "ROA": 0.05,
            "LOSS_CAP": 0.1,
            "COVERAGE": 2.0,
        }
        cases = (
            ("CL_TA", (0.1, 0.5, 1.0), False),
            ("DTA", (0.2, 0.8, 1.4), False),
            ("EBIT_TA", (-0.2, 0.0, 0.2), True),
            ("ROA", (-0.2, 0.0, 0.2), True),
            ("LOSS_CAP", (0.0, 0.5, 1.0), False),
            ("COVERAGE", (0.0, 1.5, 4.0), True),
        )

        for feature, values, reverse in cases:
            with self.subTest(feature=feature):
                scores = []
                for value in values:
                    ratios = dict(baseline, **{feature: value})
                    scores.append(fis.evaluate_ratios(ratios)["probability"])
                if reverse:
                    scores.reverse()
                self.assertLessEqual(scores[0], scores[1])
                self.assertLessEqual(scores[1], scores[2])


if __name__ == "__main__":
    unittest.main()
