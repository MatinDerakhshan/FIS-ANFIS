import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fis_anfis.dashboard import build_dashboard


class DashboardRenderingTests(unittest.TestCase):
    def test_dashboard_contains_responsive_navigation_and_financial_summary(self):
        results = pd.DataFrame([{
            "name": "شرکت نمونه",
            "CL/TA": 0.3,
            "DTA": 0.7,
            "EBIT/TA": 0.05,
            "ROA": 0.02,
            "LOSS/CAPITAL": 0.1,
            "COVERAGE": 2.0,
            "probability": 42.0,
            "level": "medium",
            "level_fa": "متوسط",
        }])

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "dashboard.html"
            build_dashboard(results, output_path)
            page = output_path.read_text(encoding="utf-8")

        self.assertIn('id="nav-links"', page)
        self.assertIn('id="signals"', page)
        self.assertIn('id="companies"', page)
        self.assertIn("prefers-reduced-motion", page)
        self.assertIn("شرکت نمونه", page)
        self.assertIn("این شاخص برای غربالگری است", page)
        self.assertIn('font-family:"Segoe UI","Noto Sans Arabic","Arial",Tahoma,sans-serif', page)
        self.assertNotIn('font-family:Tahoma,"Segoe UI"', page)
        self.assertIn('http-equiv="Cache-Control"', page)


if __name__ == "__main__":
    unittest.main()
