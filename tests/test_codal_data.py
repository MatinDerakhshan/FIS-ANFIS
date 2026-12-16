import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

from fis_anfis.codal_data import (
    CodalImportError,
    _curl,
    _choose_reports,
    _extract_accounts,
    _find_amount,
    _report_year,
)


class CodalParsingTests(unittest.TestCase):
    @patch("fis_anfis.codal_data.subprocess.run")
    @patch("fis_anfis.codal_data.shutil.which", return_value="curl.exe")
    def test_curl_retries_rate_limit_once_and_reports_actionable_error(
        self, _which, run
    ):
        run.return_value = CompletedProcess(
            args=["curl.exe"], returncode=22, stdout=b"",
            stderr=b"curl: (22) The requested URL returned error: 429",
        )

        with patch("fis_anfis.codal_data._last_request_at", None):
            with self.assertRaisesRegex(CodalImportError, "پاسخ 429") as error:
                _curl("https://example.test/report")

        self.assertEqual(run.call_count, 1)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--retry") + 1], "3")
        self.assertIn("--retry-max-time", command)
        self.assertNotIn("--retry-delay", command)
        self.assertIn("--user-agent", command)
        self.assertIn("دوباره تلاش کنید", str(error.exception))

    @patch("fis_anfis.codal_data.subprocess.run")
    @patch("fis_anfis.codal_data.shutil.which", return_value="curl.exe")
    def test_curl_waits_before_starting_a_request(self, _which, run):
        run.return_value = CompletedProcess(
            args=["curl.exe"], returncode=0, stdout=b"ok", stderr=b"",
        )

        with patch("fis_anfis.codal_data._last_request_at", 0):
            with patch(
                "fis_anfis.codal_data.time.monotonic",
                side_effect=[0.25, 0.25],
            ):
                with patch("fis_anfis.codal_data.time.sleep") as sleep:
                    self.assertEqual(_curl("https://example.test/report"), b"ok")

        sleep.assert_called_once_with(0.75)

    def test_find_amount_skips_empty_heading_and_finds_value_row(self):
        rows = [
            ["سود (زیان) خالص", "", ""],
            ["سود (زیان) خالص", "۱,۸۰۲", "۱,۳۷۵"],
        ]

        self.assertEqual(_find_amount(rows, ("سود (زیان) خالص",)), 1802)

    def test_find_amount_skips_repeated_label_and_finds_first_number(self):
        rows = [
            ["جمع دارایی\u200cها", "جمع دارایی\u200cها", "۴,۲۲۳,۰۲۶", "۲,۹۲۵,۷۴۵"],
            ["سرمایه", "سرمایه", "۶۶۰,۰۰۰", "۶۶۰,۰۰۰"],
        ]

        self.assertEqual(_find_amount(rows, ("جمع دارایی‌ها",)), 4223026)
        self.assertEqual(_find_amount(rows, ("سرمایه",)), 660000)

    def test_net_income_accepts_post_tax_variant(self):
        rows = [["سود (زیان) خالص پس از کسر مالیات", "۳۵۴,۴۴۵", "۲۷۰,۵۷۷"]]

        self.assertEqual(
            _find_amount(
                rows,
                ("سود (زیان) خالص", "سود (زیان) خالص پس از کسر مالیات"),
                ("سودزیانخالصپسازکسرمالیات",),
            ),
            354445,
        )

    def test_net_income_accepts_variant_without_parentheses(self):
        rows = [["سود زیان خالص عملیات در حال تداوم", "۲,۳۲۲,۲۲۹", "۱,۶۰۰,۶۶۶"]]

        self.assertEqual(
            _find_amount(
                rows,
                ("سود (زیان) خالص", "سود زیان خالص عملیات در حال تداوم"),
                ("سودزیانخالص",),
            ),
            2322229,
        )

    def test_choose_reports_accepts_api_results_with_a_different_symbol_field(self):
        reports = [
            {
                "Symbol": "نماد-کامل",
                "Title": f"صورت‌های مالی تلفیقی سال مالی منتهی به {1400 + offset}/12/29 (حسابرسی شده)",
                "TracingNo": 1000 + offset,
                "ExcelUrl": f"https://example.test/{offset}.xlsx",
            }
            for offset in range(5)
        ]

        consolidated, selected = _choose_reports(reports, "نماد")

        self.assertTrue(consolidated)
        self.assertEqual(set(selected), {1400, 1401, 1402, 1403, 1404})

    def test_choose_reports_falls_back_per_year_across_statement_scopes(self):
        reports = [
            {
                "Title": f"صورت‌های مالی سال مالی منتهی به {year}/12/29 (حسابرسی شده)",
                "TracingNo": 1000 + year,
                "ExcelUrl": f"https://example.test/{year}.xlsx",
            }
            for year in (1400, 1401, 1402)
        ] + [
            {
                "Title": f"صورت‌های مالی تلفیقی سال مالی منتهی به {year}/12/29 (حسابرسی شده)",
                "TracingNo": 2000 + year,
                "ExcelUrl": f"https://example.test/consolidated-{year}.xlsx",
            }
            for year in (1403, 1404)
        ]

        _, selected = _choose_reports(reports, "وآذر")

        self.assertEqual(set(selected), {1400, 1401, 1402, 1403, 1404})
        self.assertIn("تلفیقی", selected[1403]["Title"])
        self.assertNotIn("تلفیقی", selected[1402]["Title"])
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
