# -*- coding: utf-8 -*-
"""Fetch and normalize audited annual statements from Codal."""
import json
import math
import re
import shutil
import subprocess
import unicodedata
from html.parser import HTMLParser
from urllib.parse import urlencode, urljoin


CODAL_API = "https://search.codal.ir/api/search/v2/q"
CODAL_BASE = "https://codal.ir"
TARGET_YEARS = tuple(range(1400, 1405))
MAX_RESPONSE_BYTES = 30 * 1024 * 1024

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


class CodalImportError(ValueError):
    """Raised when Codal data cannot be retrieved or normalized safely."""


class _StatementParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.row = None
        self.cell = None
        self.rows = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "table":
            self.depth += 1
        elif tag == "tr" and self.depth:
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"td", "th"} and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.depth:
            self.depth -= 1


def _curl(url, timeout=60):
    executable = shutil.which("curl.exe") or shutil.which("curl")
    if not executable:
        raise CodalImportError("برای دریافت گزارش کدال، curl باید روی سیستم نصب باشد.")
    try:
        response = subprocess.run(
            [executable, "--fail", "--location", "--silent", "--show-error",
             "--compressed", "--max-time", str(timeout), url],
            check=False,
            capture_output=True,
            timeout=timeout + 5,
        )
    except subprocess.TimeoutExpired as error:
        raise CodalImportError("دریافت داده از کدال بیش از زمان مجاز طول کشید.") from error
    if response.returncode:
        detail = response.stderr.decode("utf-8", errors="replace").strip()
        raise CodalImportError(f"ارتباط با کدال ناموفق بود: {detail or 'خطای دریافت'}")
    if len(response.stdout) > MAX_RESPONSE_BYTES:
        raise CodalImportError("حجم پاسخ کدال بیش از حد مجاز است.")
    return response.stdout


def _normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).translate(_DIGITS)
    text = (text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
            .replace("\u200c", "").replace("\u200e", "").replace("\u200f", ""))
    return re.sub(r"[\s_\-()（）.،,/]+", "", text).lower()


def _amount(value):
    value = str(value).strip().translate(_DIGITS)
    if not value or value.lower() in {"-", "—", "--", "n/a", "na"}:
        return None
    negative = value.startswith("(") and value.endswith(")")
    value = value.strip("()").replace(",", "").replace("٬", "").replace("،", "")
    value = value.replace("−", "-").replace("–", "-").replace("٫", ".").replace(" ", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value):
        return None
    number = float(value)
    return -abs(number) if negative else number


def _report_year(title):
    title = unicodedata.normalize("NFKC", str(title)).translate(_DIGITS)
    if "سال مالی" not in title or "میان‌دوره" in title or "میان دوره" in title:
        return None
    match = re.search(r"سال\s*مالی\s*منتهی\s*به\s*(14\d{2})/\d{1,2}/\d{1,2}", title)
    if not match:
        match = re.search(r"(14\d{2})/\d{1,2}/\d{1,2}", title)
    return int(match.group(1)) if match else None


def _annual_reports(symbol):
    params = {
        "Symbol": symbol,
        "Mains": "true",
        "Childs": "false",
        "Audited": "true",
        "NotAudited": "false",
        "IsNotAudited": "false",
        "CompanyState": "0",
        "FromDate": "1400/01/01",
        "ToDate": "1405/12/29",
    }
    reports = {}
    page_number = 1
    total = None
    while total is None or len(reports) < total:
        page = dict(params, PageNumber=page_number)
        url = CODAL_API + "?" + urlencode(page)
        try:
            payload = json.loads(_curl(url, timeout=45).decode("utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise CodalImportError("پاسخ جست‌وجوی کدال JSON معتبر نبود.") from error
        letters = payload.get("Letters")
        if not isinstance(letters, list):
            raise CodalImportError("ساختار پاسخ جست‌وجوی کدال قابل‌شناسایی نیست.")
        if total is None:
            total = int(payload.get("Total", len(letters)))
        for report in letters:
            if not isinstance(report, dict):
                continue
            year = _report_year(report.get("Title", ""))
            if year in TARGET_YEARS and report.get("ExcelUrl"):
                tracing_no = report.get("TracingNo")
                reports[str(tracing_no or report.get("ExcelUrl"))] = report
        if not letters or len(letters) < 1:
            break
        page_number += 1
        if page_number > 50:
            raise CodalImportError("تعداد صفحه‌های جست‌وجوی کدال بیش از حد انتظار است.")

    if not reports:
        raise CodalImportError(f"برای نماد «{symbol}» گزارش سالانه‌ی حسابرسی‌شده‌ای در سال‌های ۱۴۰۰ تا ۱۴۰۴ پیدا نشد.")
    return list(reports.values())


def _choose_reports(reports, symbol):
    candidates = {}
    for report in reports:
        if _normalize(report.get("Symbol", "")) != _normalize(symbol):
            continue
        year = _report_year(report.get("Title", ""))
        if year not in TARGET_YEARS:
            continue
        consolidated = "تلفیقی" in _normalize(report.get("Title", ""))
        candidates.setdefault(consolidated, {}).setdefault(year, []).append(report)

    if not candidates:
        raise CodalImportError(f"گزارش سالانه برای نماد «{symbol}» پیدا نشد.")
    consolidated = max(candidates, key=lambda group: (len(candidates[group]), group))
    selected = {}
    for year, year_reports in candidates[consolidated].items():
        selected[year] = max(year_reports, key=lambda item: int(item.get("TracingNo") or 0))
    missing = sorted(set(TARGET_YEARS) - set(selected))
    if missing:
        raise CodalImportError(
            f"گزارش حسابرسی‌شده‌ی نماد «{symbol}» برای سال‌های {', '.join(map(str, missing))} در کدال پیدا نشد."
        )
    return consolidated, selected


def _find_amount(rows, exact_labels, starts_with=()):
    exact = {_normalize(label) for label in exact_labels}
    prefixes = tuple(_normalize(label) for label in starts_with)
    for row in rows:
        if len(row) < 2:
            continue
        label = _normalize(row[0])
        if label not in exact and not any(label.startswith(prefix) for prefix in prefixes):
            continue
        first_value = next((cell for cell in row[1:] if str(cell).strip()), None)
        return _amount(first_value) if first_value is not None else None
    return None


def _extract_accounts(html, symbol, year, report, consolidated):
    if isinstance(html, bytes):
        try:
            html = html.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise CodalImportError(f"کدگذاری گزارش سال {year} قابل‌خواندن نیست.") from error
    parser = _StatementParser()
    parser.feed(html)
    rows = parser.rows
    accounts = {
        "total_assets": _find_amount(rows, ("جمع دارایی‌ها", "جمع دارایی")),
        "current_liabilities": _find_amount(
            rows, ("جمع بدهی‌های جاری", "جمع بدهی جاری"),
            ("جمع بدهی‌های جاری", "جمع بدهی جاری"),
        ),
        "ebit": _find_amount(rows, ("سود (زیان) عملیاتی", "سود عملیاتی")),
        "net_income": _find_amount(rows, ("سود (زیان) خالص", "سود خالص")),
        "total_debt": _find_amount(rows, ("جمع بدهی‌ها", "جمع بدهی")),
        "registered_capital": _find_amount(rows, ("سرمایه",)),
        "interest_expense": _find_amount(rows, ("هزینه‌های مالی", "هزینه مالی")),
    }
    retained = _find_amount(rows, ("سود انباشته", "سود (زیان) انباشته"))
    direct_loss = _find_amount(rows, ("زیان انباشته",))
    if direct_loss is not None:
        accounts["accumulated_loss"] = abs(direct_loss)
    elif retained is not None:
        accounts["accumulated_loss"] = max(-retained, 0.0)
    else:
        accounts["accumulated_loss"] = None

    missing = [key for key, value in accounts.items() if value is None]
    if missing:
        raise CodalImportError(
            f"قلم‌های لازم در گزارش سال {year} نماد «{symbol}» پیدا نشد: {', '.join(missing)}"
        )
    if accounts["total_assets"] <= 0 or accounts["registered_capital"] <= 0:
        raise CodalImportError(f"دارایی کل یا سرمایه‌ی ثبتی در گزارش سال {year} معتبر نیست.")

    title = str(report.get("Title", ""))
    company = str(report.get("CompanyName") or symbol).strip()
    report_url = urljoin(CODAL_BASE, str(report.get("Url") or ""))
    return {
        "name": f"{company} / {symbol} / {year}",
        "symbol": symbol,
        "fiscal_year": year,
        **accounts,
        "source_url": report_url,
        "tracing_no": report.get("TracingNo"),
        "report_title": title,
        "statement_scope": "تلفیقی" if consolidated else "شرکت اصلی",
    }


def fetch_annual_data(symbol):
    """Return one normalized record per audited fiscal year from 1400 through 1404."""
    symbol = str(symbol).strip()
    if not symbol or len(symbol) > 24 or any(ch.isspace() for ch in symbol):
        raise CodalImportError("نماد بورسی معتبر وارد کنید (بدون فاصله و حداکثر ۲۴ نویسه).")
    reports = _annual_reports(symbol)
    consolidated, selected = _choose_reports(reports, symbol)
    rows = []
    for year in TARGET_YEARS:
        report = selected[year]
        html = _curl(str(report["ExcelUrl"]))
        rows.append(_extract_accounts(html, symbol, year, report, consolidated))
    return rows
