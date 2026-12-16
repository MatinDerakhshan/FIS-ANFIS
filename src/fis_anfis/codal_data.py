# -*- coding: utf-8 -*-
"""Fetch and normalize audited annual statements from Codal."""
import json
import math
import re
import shutil
import subprocess
import threading
import time
import unicodedata
from html.parser import HTMLParser
from urllib.parse import urlencode, urljoin, urlsplit


CODAL_API = "https://search.codal.ir/api/search/v2/q"
CODAL_BASE = "https://codal.ir"
TARGET_YEARS = tuple(range(1400, 1405))
MAX_RESPONSE_BYTES = 30 * 1024 * 1024
REQUEST_INTERVAL_SECONDS = 5.0
_last_request_at = None
_request_lock = threading.Lock()

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


class CodalImportError(ValueError):
    """Raised when Codal data cannot be retrieved or normalized safely."""


class CodalFetchError(CodalImportError):
    """Raised when a Codal request fails and should not be retried via another report."""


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
    global _last_request_at
    executable = shutil.which("curl.exe") or shutil.which("curl")
    if not executable:
        raise CodalFetchError("برای دریافت گزارش کدال، curl باید روی سیستم نصب باشد.")
    with _request_lock:
        now = time.monotonic()
        if _last_request_at is not None:
            delay = REQUEST_INTERVAL_SECONDS - (now - _last_request_at)
            if delay > 0:
                time.sleep(delay)
        _last_request_at = time.monotonic()

    try:
        response = subprocess.run(
            [executable, "--fail", "--location", "--silent", "--show-error",
             "--user-agent", "FIS-ANFIS/1.0 Codal data importer",
             "--compressed", "--max-time", str(timeout), url],
            check=False,
            capture_output=True,
            timeout=timeout + 15,
        )
    except subprocess.TimeoutExpired as error:
        raise CodalFetchError("دریافت داده از کدال بیش از زمان مجاز طول کشید.") from error
    if response.returncode:
        detail = response.stderr.decode("utf-8", errors="replace").strip()
        if re.search(r"\b429\b", detail):
            raise CodalFetchError(
                f"کدال ({urlsplit(url).hostname or 'سرویس'}) به‌دلیل محدودیت تعداد درخواست‌ها پاسخ 429 داد. "
                "تلاش‌های تکراری را متوقف کنید و بعداً دوباره امتحان کنید؛ "
                "در این فاصله می‌توانید فایل CSV یا JSON را بارگذاری کنید."
            )
        raise CodalFetchError(f"ارتباط با کدال ناموفق بود: {detail or 'خطای دریافت'}")
    if len(response.stdout) > MAX_RESPONSE_BYTES:
        raise CodalFetchError("حجم پاسخ کدال بیش از حد مجاز است.")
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
    normalized = _normalize(title)
    if ("میاندوره" in normalized or "میاندورهی" in normalized or
            "دورهسهماهه" in normalized or "دوره۶ماهه" in normalized):
        return None
    if "سال مالی" not in title and "سالمالی" not in normalized:
        return None
    match = re.search(r"(14\d{2})/\d{1,2}/\d{1,2}", title)
    if not match:
        match = re.search(r"\b(14\d{2})\b", title)
    if not match:
        return None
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
    fetched_count = 0
    while total is None or fetched_count < total:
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
        fetched_count += len(letters)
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
        year = _report_year(report.get("Title", ""))
        if year not in TARGET_YEARS:
            continue
        consolidated = "تلفیقی" in _normalize(report.get("Title", ""))
        candidates.setdefault(consolidated, {}).setdefault(year, []).append(report)

    if not candidates:
        raise CodalImportError(f"گزارش سالانه برای نماد «{symbol}» پیدا نشد.")

    selected = {}
    consolidated_count = 0
    for year in TARGET_YEARS:
        consolidated_reports = candidates.get(True, {}).get(year, [])
        main_reports = candidates.get(False, {}).get(year, [])
        year_reports = consolidated_reports or main_reports
        if not year_reports:
            continue
        chosen = max(year_reports, key=lambda item: int(item.get("TracingNo") or 0))
        selected[year] = chosen
        if chosen in consolidated_reports:
            consolidated_count += 1

    missing = sorted(set(TARGET_YEARS) - set(selected))
    if missing:
        raise CodalImportError(
            f"گزارش حسابرسی‌شده‌ی نماد «{symbol}» برای سال‌های {', '.join(map(str, missing))} در کدال پیدا نشد."
        )
    return consolidated_count > len(selected) / 2, selected


def _find_amount(rows, exact_labels, starts_with=()):
    exact = {_normalize(label) for label in exact_labels}
    prefixes = tuple(_normalize(label) for label in starts_with)
    for labels, as_prefix in ((exact, False), (set(), True)):
        for row in rows:
            if len(row) < 2:
                continue
            label = _normalize(row[0])
            if as_prefix:
                if not any(label.startswith(prefix) for prefix in prefixes):
                    continue
            elif label not in labels:
                continue
            for value in row[1:]:
                if not str(value).strip():
                    continue
                amount = _amount(value)
                if amount is not None:
                    return amount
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
        "total_assets": _find_amount(
            rows,
            ("جمع دارایی‌ها", "جمع دارایی", "جمع داراییهای",
             "جمع داراییهای غیرجاری و جاری", "جمع داراییهای جاری و غیرجاری",
             "جمع دارائیها", "جمع دارائيها"),
            ("جمعداراییها", "جمعدارایی", "جمعدارائیها", "جمعدارائيها"),
        ),
        "current_liabilities": _find_amount(
            rows,
            ("جمع بدهی‌های جاری", "جمع بدهی جاری", "جمع بدهیهای جاری", "بدهی‌های جاری"),
            ("جمع بدهی‌های جاری", "جمع بدهی جاری", "جمع بدهیهای جاری"),
        ),
        "ebit": _find_amount(
            rows,
            ("سود (زیان) عملیاتی", "سود عملیاتی", "سود زیان عملیاتی"),
        ),
        "net_income": _find_amount(
            rows,
            ("سود (زیان) خالص", "سود خالص", "سود زیان خالص",
             "سود (زیان) خالص پس از کسر مالیات",
             "سود زیان خالص پس از کسر مالیات",
             "سود زیان خالص عملیات در حال تداوم",
             "سود زیان خالص سال"),
            ("سودزیانخالصپسازکسرمالیات", "سودزیانخالص", "سودخالص"),
        ),
        "total_debt": _find_amount(
            rows,
            ("جمع بدهی‌ها", "جمع بدهی", "جمع بدهیهای جاری و غیرجاری"),
        ),
        "registered_capital": _find_amount(
            rows,
            ("سرمایه", "سرمایه ثبتی", "سرمایه ثبت شده",
             "سرمایه ثبتشده", "سرمایه شرکت"),
        ),
        "interest_expense": _find_amount(
            rows,
            ("هزینه‌های مالی", "هزینه مالی", "هزينههای مالی"),
        ),
    }
    retained = _find_amount(rows, ("سود انباشته", "سود (زیان) انباشته"))
    direct_loss = _find_amount(rows, ("زیان انباشته",))
    if direct_loss is not None:
        accounts["accumulated_loss"] = abs(direct_loss)
    elif retained is not None:
        accounts["accumulated_loss"] = max(-retained, 0.0)
    else:
        accounts["accumulated_loss"] = None

    for optional_key in ("current_liabilities", "ebit", "total_debt",
                         "accumulated_loss", "interest_expense"):
        if accounts[optional_key] is None:
            accounts[optional_key] = 0.0

    required = ("total_assets", "net_income", "registered_capital")
    missing = [key for key in required if accounts[key] is None]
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
    _, selected = _choose_reports(reports, symbol)
    rows = []
    for year in TARGET_YEARS:
        same_year = [
            report for report in reports
            if _report_year(report.get("Title", "")) == year
        ]
        ordered = [selected[year]] + [
            report for report in same_year
            if report is not selected[year]
        ]
        ordered.sort(
            key=lambda report: int(report.get("TracingNo") or 0),
            reverse=True,
        )
        last_error = None
        for report in ordered:
            try:
                html = _curl(str(report["ExcelUrl"]))
                report_consolidated = "تلفیقی" in _normalize(report.get("Title", ""))
                rows.append(_extract_accounts(html, symbol, year, report, report_consolidated))
                break
            except CodalFetchError:
                raise
            except CodalImportError as error:
                last_error = error
        else:
            raise last_error or CodalImportError(
                f"گزارش قابل استخراج برای نماد «{symbol}» در سال {year} پیدا نشد."
            )
    return rows
