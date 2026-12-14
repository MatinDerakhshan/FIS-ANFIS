import unittest

from fis_anfis.anfis_fis import level_of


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


if __name__ == "__main__":
    unittest.main()
