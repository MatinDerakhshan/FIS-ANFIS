import unittest

from fis_anfis.codal_data import _extract_accounts, _report_year


class CodalParsingTests(unittest.TestCase):
    def test_extracts_current_period_values_and_negative_retained_earnings(self):
        html = """
        <table>
          <tr><th>شرح</th><th>سال جاری</th><th>سال قبل</th></tr>
          <tr><td>سود (زیان) عملیاتی</td><td>۱,۵۰۲</td><td>۱,۱۹۴</td></tr>
          <tr><td>هزینه‏‌هاى مالى</td><td>(۳۰۰)</td><td>(۲۵۰)</td></tr>
          <tr><td>سود (زیان) خالص</td><td>(۱۲۰)</td><td>۸۰</td></tr>
          <tr><td>جمع دارایی‌ها</td><td>۹,۰۰۰</td><td>۸,۰۰۰</td></tr>
          <tr><td>جمع بدهی‌های جاری</td><td>۳,۰۰۰</td><td>۲,۵۰۰</td></tr>
          <tr><td>جمع بدهی‌ها</td><td>۵,۰۰۰</td><td>۴,۰۰۰</td></tr>
          <tr><td>سرمایه</td><td>۱,۰۰۰</td><td>۹۰۰</td></tr>
          <tr><td>سود انباشته</td><td>(۶۰۰)</td><td>(۴۰۰)</td></tr>
        </table>
        """
        report = {
            "Title": "صورت‌های مالی تلفیقی سال مالی منتهی به ۱۴۰۴/۱۲/۲۹",
            "CompanyName": "آزمایش",
            "TracingNo": 123,
            "Url": "/Reports/Decision.aspx?TracingNo=123",
        }

        result = _extract_accounts(html, "آزمایش", 1404, report, True)

        self.assertEqual(result["ebit"], 1502)
        self.assertEqual(result["net_income"], -120)
        self.assertEqual(result["interest_expense"], -300)
        self.assertEqual(result["total_assets"], 9000)
        self.assertEqual(result["current_liabilities"], 3000)
        self.assertEqual(result["total_debt"], 5000)
        self.assertEqual(result["registered_capital"], 1000)
        self.assertEqual(result["accumulated_loss"], 600)
        self.assertEqual(result["fiscal_year"], 1404)
        self.assertEqual(result["tracing_no"], 123)

    def test_report_year_ignores_interim_reports(self):
        self.assertEqual(
            _report_year("صورت‌های مالی سال مالی منتهی به ۱۴۰۲/۱۲/۲۹"),
            1402,
        )
        self.assertIsNone(
            _report_year("صورت‌های مالی میان‌دوره‌ای دوره ۶ ماهه منتهی به ۱۴۰۲/۰۶/۳۱")
        )


if __name__ == "__main__":
    unittest.main()
