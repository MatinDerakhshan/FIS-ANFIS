import unittest

import pandas as pd

from fis_anfis.run_fis import _load_codal_symbols, clean, to_number


class InputNormalizationTests(unittest.TestCase):
    def test_codal_symbol_list_is_loaded_and_deduplicated(self):
        symbols = _load_codal_symbols()

        self.assertIn("فولاد", symbols)
        self.assertIn("ذوب", symbols)
        self.assertNotIn("نماد", symbols)
        self.assertEqual(len(symbols), len(set(symbols)))
    def test_to_number_parses_parenthesized_and_unicode_negative_values(self):
        self.assertEqual(to_number("(۳۴۹٬۸۱۱)"), -349811)
        self.assertEqual(to_number("−12.5"), -12.5)

    def test_clean_normalizes_interest_and_preserves_company_group(self):
        source = pd.DataFrame([{
            "name": "شرکت نمونه",
            "symbol": "نماد",
            "fiscal_year": "۱۴۰۲",
            "total_assets": "1000",
            "current_liabilities": "200",
            "ebit": "100",
            "net_income": "50",
            "total_debt": "400",
            "registered_capital": "150",
            "interest_expense": "-25",
        }])

        cleaned, rejected, _ = clean(source)

        self.assertTrue(rejected.empty)
        self.assertEqual(cleaned.loc[0, "interest_expense"], 25)
        self.assertEqual(cleaned.loc[0, "group"], "نماد")
        self.assertEqual(cleaned.loc[0, "fiscal_year"], 1402)

    def test_clean_does_not_treat_generated_row_names_as_company_groups(self):
        source = pd.DataFrame([{
            "total_assets": 1000,
            "current_liabilities": 200,
            "ebit": 100,
            "net_income": 50,
            "total_debt": 400,
            "registered_capital": 150,
        }])

        cleaned, _, _ = clean(source)

        self.assertNotIn("group", cleaned.columns)


if __name__ == "__main__":
    unittest.main()
