# -*- coding: utf-8 -*-
"""
اجرای FIS روی فایل CSV یا JSON
استفاده:  py -m fis_anfis.run_fis
نیاز:     pip install pandas numpy scikit-fuzzy matplotlib networkx packaging
"""
import base64
import json
import logging
import os
import re
import sys
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from .fis_bankruptcy import BankruptcyFIS, FA
from .dashboard import build_dashboard
from .codal_data import CodalImportError, fetch_annual_data

# ----------------------------------------------------------------- نام ستون‌ها
# نام‌های قابل قبول (فارسی و انگلیسی) برای هر فیلد. مقایسه بدون فاصله/خط‌تیره و بدون حساسیت به حروف.
ALIASES = {
    "name": ["name", "company", "companyname", "نام", "نامشرکت", "شرکت"],
    "group": ["company_id", "issuer_id", "issuer", "symbol", "شناسهشرکت", "کدشرکت", "نماد"],
    "fiscal_year": ["fiscal_year", "year", "سالمالی", "سال"],
    "total_assets": ["totalassets", "assets", "ta", "جمعداراییها", "داراییها", "جمعدارایی", "کلدارایی"],
    "current_liabilities": ["currentliabilities", "cl", "بدهیجاری", "بدهیهایجاری"],
    "ebit": ["ebit", "operatingincome", "operatingprofit", "سودعملیاتی", "سودوزیانعملیاتی"],
    "net_income": ["netincome", "netprofit", "ni", "سودخالص", "سودبعدازمالیات", "سودپسازمالیات", "سودخالصپسازمالیات"],
    "total_debt": ["totaldebt", "totalliabilities", "liabilities", "td", "کلبدهی", "جمعبدهیها", "بدهیها", "جمعبدهی"],
    "accumulated_loss": ["accumulatedloss", "زیانانباشته"],
    "retained_earnings": ["retainedearnings", "سودانباشته", "سودوزیانانباشته"],
    "registered_capital": ["registeredcapital", "capital", "sharecapital", "سرمایه", "سرمایهثبتی"],
    "interest_expense": ["interestexpense", "financialcost", "interest", "هزینهمالی", "هزینههایمالی", "هزینهبهره"],
    "label": ["label", "target", "distressed", "bankrupt", "y", "برچسب", "ورشکسته", "درمانده", "وضعیت"],
    "dta_ratio": ["dta", "debttoassets", "debtratio", "نسبتبدهیبهدارایی"],
}
REQUIRED = ["total_assets", "current_liabilities", "ebit", "net_income", "registered_capital"]

_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


_POS = {"1", "true", "yes", "y", "بله", "ورشکسته", "درمانده", "بحرانی"}
_NEG = {"0", "false", "no", "n", "خیر", "سالم"}


def to_label(x):
    s = str(x).strip().lower().translate(_FA_DIGITS)
    if s in _POS:
        return 1.0
    if s in _NEG:
        return 0.0
    return to_number(s)


def norm_key(s):
    s = str(s).translate(_FA_DIGITS).lower()
    s = s.replace("ي", "ی").replace("ك", "ک").replace("\u200c", "")
    return re.sub(r"[\s_\-\(\)\.،,/]+", "", s)


def to_number(x):
    """تبدیل مقدار تمیز‌نشده به عدد: ارقام فارسی، جداکننده هزارگان، پرانتز منفی، درصد، علامت منفی یونیکد."""
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().translate(_FA_DIGITS)
    if s == "" or s.lower() in {"nan", "null", "none", "-", "—", "n/a", "na"}:
        return np.nan
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    s = s.replace("−", "-").replace("–", "-").replace("٬", "").replace("،", "").replace(",", "")
    s = s.replace("٫", ".").replace("%", "").replace(" ", "")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return -abs(v) if neg else v


# ----------------------------------------------------------------- خواندن فایل
def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        last = None
        for enc in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc, sep=None, engine="python", dtype=str)
            except Exception as e:  # noqa
                last = e
        raise ValueError(f"خواندن CSV ممکن نشد: {last}")
    if ext == ".json":
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict):
            lists = [v for v in data.values() if isinstance(v, list)]
            if lists:                                   # {"companies": [ ... ]}
                data = lists[0]
            elif all(isinstance(v, dict) for v in data.values()):   # {"شرکت۱": {...}, ...}
                data = [{"name": k, **v} for k, v in data.items()]
            else:                                       # یک رکورد تنها
                data = [data]
        return pd.DataFrame(data).astype(object)
    raise ValueError("فقط فایل CSV یا JSON پشتیبانی می‌شود.")


# ----------------------------------------------------------------- تمیزکاری
def clean(df):
    report = []
    n0 = len(df)
    df = df.dropna(how="all").copy()
    df.columns = [str(c) for c in df.columns]

    # نگاشت ستون‌ها
    rename, used = {}, set()
    for col in df.columns:
        k = norm_key(col)
        for field, al in ALIASES.items():
            if field not in used and k in [norm_key(a) for a in al]:
                rename[col] = field
                used.add(field)
                break
    df = df.rename(columns=rename)
    unknown = [c for c in df.columns if c not in ALIASES]
    if unknown:
        report.append(f"ستون‌های نامربوط نادیده گرفته شد: {unknown}")

    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"ستون‌های ضروری پیدا نشد: {missing_cols}\n"
                         f"ستون‌های موجود: {list(df.columns)}")
    if "total_debt" not in df.columns and "dta_ratio" not in df.columns:
        raise ValueError("ستون «کل بدهی» (total_debt) یا «نسبت بدهی به دارایی» (dta) لازم است.")

    has_company_name = "name" in df.columns

    # نام شرکت
    if "name" not in df.columns:
        if "group" in df.columns:
            df["name"] = df["group"]
        else:
            df["name"] = [f"شرکت_{i + 1}" for i in range(len(df))]
    df["name"] = df["name"].astype(str).str.strip()
    if "group" not in df.columns and has_company_name:
        df["group"] = df["name"]

    # اعداد
    if "label" in df.columns:
        df["label"] = df["label"].map(to_label)
    num_cols = [c for c in ALIASES if c not in ("name", "group", "label") and c in df.columns]
    for c in num_cols:
        df[c] = df[c].map(to_number)

    # کل بدهی از نسبت (اگر ستون مستقیم نبود)
    if "total_debt" not in df.columns:
        df["total_debt"] = df["dta_ratio"] * df["total_assets"]
    elif "dta_ratio" in df.columns:
        m = df["total_debt"].isna() & df["dta_ratio"].notna()
        df.loc[m, "total_debt"] = df.loc[m, "dta_ratio"] * df.loc[m, "total_assets"]

    # زیان انباشته (از سود انباشته منفی یا ستون مستقیم)
    if "accumulated_loss" in df.columns and "retained_earnings" in df.columns:
        m = df["accumulated_loss"].isna() & df["retained_earnings"].notna()
        df.loc[m, "accumulated_loss"] = (-df.loc[m, "retained_earnings"]).clip(lower=0)
    if "accumulated_loss" not in df.columns:
        if "retained_earnings" in df.columns:
            df["accumulated_loss"] = (-df["retained_earnings"]).clip(lower=0)
            report.append("زیان انباشته از «سود انباشته» (مقادیر منفی) محاسبه شد.")
        else:
            df["accumulated_loss"] = 0.0
            report.append("هشدار: ستون زیان انباشته نبود، صفر فرض شد (اثر ماده ۱۴۱ دیده نمی‌شود).")
    if "interest_expense" not in df.columns:
        df["interest_expense"] = np.nan
        report.append("هشدار: ستون هزینه مالی نبود، پوشش بهره «ایمن» فرض شد.")
    df["accumulated_loss"] = df["accumulated_loss"].fillna(0).abs()
    df["interest_expense"] = df["interest_expense"].fillna(0).abs()

    # حذف تکراری
    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        report.append(f"{before - len(df)} ردیف تکراری حذف شد.")

    # اعتبارسنجی ردیف‌ها
    need = REQUIRED + ["total_debt"]
    bad = df[need].isna().any(axis=1) | (df["total_assets"] <= 0) | (df["registered_capital"] <= 0)
    rejected = df[bad].copy()
    df = df[~bad].copy()
    if len(rejected):
        report.append(f"{len(rejected)} ردیف به‌علت داده ناقص/نامعتبر کنار گذاشته شد: "
                      f"{rejected['name'].tolist()}")

    # بدهی منفی یا جاری بزرگ‌تر از کل بدهی: فقط هشدار
    odd = df[df["current_liabilities"] > df["total_debt"] * 1.0001]["name"].tolist()
    if odd:
        report.append(f"هشدار: بدهی جاری بیشتر از کل بدهی است (بررسی کنید): {odd}")

    cols = ["name"] + [c for c in ["total_assets", "current_liabilities", "ebit", "net_income",
                                   "total_debt", "accumulated_loss", "registered_capital",
                                   "interest_expense"]]
    cols.extend(c for c in ("group", "fiscal_year") if c in df.columns)
    if "label" in df.columns:
        cols.append("label")
    df = df[cols].reset_index(drop=True)
    report.insert(0, f"{n0} ردیف خوانده شد، {len(df)} ردیف معتبر پردازش می‌شود.")
    return df, rejected, report


# ----------------------------------------------------------------- پردازش
def run(df):
    fis = BankruptcyFIS()
    rows = []
    for _, r in df.iterrows():
        raw = {k: r[k] for k in ["total_assets", "current_liabilities", "ebit", "net_income",
                                 "total_debt", "accumulated_loss", "registered_capital",
                                 "interest_expense"]}
        ratios = fis.ratios(**raw)
        out = fis.evaluate_ratios(ratios)
        rows.append({
            "name": r["name"],
            "CL/TA": round(ratios["CL_TA"], 3),
            "DTA": round(ratios["DTA"], 3),
            "EBIT/TA": round(ratios["EBIT_TA"], 3),
            "ROA": round(ratios["ROA"], 3),
            "LOSS/CAPITAL": round(ratios["LOSS_CAP"], 3),
            "COVERAGE": round(ratios["COVERAGE"], 2),
            "leverage_risk": round(out["leverage_risk"], 1),
            "profit_risk": round(out["profit_risk"], 1),
            "probability": round(out["probability"], 1),
            "level": out["level"],
            "level_fa": FA[out["level"]],
        })
    out_df = pd.DataFrame(rows)
    if "label" in df.columns:
        out_df["label"] = df["label"].values
    return out_df


def _publish_analysis(table, filename, codal_records=None):
    cleaned, rejected, report = clean(table)
    if cleaned.empty:
        raise ValueError("هیچ ردیف معتبری برای پردازش باقی نماند.")
    result = run(cleaned).sort_values("probability", ascending=False).reset_index(drop=True)
    notes = []
    if codal_records:
        provenance = pd.DataFrame(codal_records)[[
            "name", "symbol", "fiscal_year", "source_url", "tracing_no",
            "statement_scope", "total_assets", "current_liabilities", "ebit",
            "net_income", "total_debt", "accumulated_loss",
            "registered_capital", "interest_expense",
        ]]
        result = result.merge(provenance, on="name", how="left", validate="one_to_one")
        notes.append("داده‌ها از صورت‌های مالی سالانه‌ی حسابرسی‌شده‌ی کدال استخراج شده‌اند.")
        notes.append("برای حفظ ردگیری، نشانی گزارش و کد پیگیری در فایل CSV خروجی ثبت شده‌اند.")
        notes.extend(
            f"سال {row['fiscal_year']} ({row['statement_scope']}): {row['source_url']} "
            f"(کد پیگیری {row['tracing_no']})"
            for row in codal_records
        )
        APP_STATE["codal_csv"] = pd.DataFrame(codal_records).to_csv(
            index=False
        ).encode("utf-8-sig")
    else:
        APP_STATE["codal_csv"] = None

    with tempfile.TemporaryDirectory() as output_dir:
        dashboard_path = os.path.join(output_dir, "dashboard.html")
        build_dashboard(result, dashboard_path, {
            "title": "داشبورد ریسک مالی",
            "engine": "FIS ممدانی سلسله‌مراتبی",
            "source": filename,
            "cleaning": report,
            "notes": notes,
        })
        with open(dashboard_path, "r", encoding="utf-8") as dashboard:
            APP_STATE["dashboard"] = dashboard.read()
    APP_STATE["csv"] = result.to_csv(index=False).encode("utf-8-sig")
    APP_STATE["json"] = result.to_json(
        orient="records", force_ascii=False, indent=2
    ).encode("utf-8")
    preview = result[[
        "name", "probability", "level_fa", "DTA", "ROA"
    ]].head(10).to_dict(orient="records")
    return {
        "count": len(result),
        "codal_import": bool(codal_records),
        "average_risk": round(float(result["probability"].mean()), 1),
        "high_risk": int(result["level"].isin(["high", "critical"]).sum()),
        "rejected_count": len(rejected),
        "rejected_names": rejected["name"].astype(str).head(10).tolist(),
        "report": report,
        "preview": preview,
    }


# ----------------------------------------------------------------- اجرای تعاملی
def ask_path():
    while True:
        p = input("آدرس فایل CSV یا JSON را وارد کنید: ").strip().strip('"').strip("'")
        if not p:
            continue
        p = os.path.expanduser(p)
        if os.path.isfile(p):
            return p
        print("فایل پیدا نشد. دوباره تلاش کنید.")


def run_cli(path):
    try:
        df = read_table(path)
        df, rejected, report = clean(df)
    except Exception as e:
        print("خطا:", e)
        sys.exit(1)

    print("\n--- گزارش تمیزکاری ---")
    for line in report:
        print("•", line)
    if df.empty:
        print("هیچ ردیف معتبری برای پردازش نبود.")
        sys.exit(1)

    print("\nدر حال اجرای FIS ...")
    res = run(df).sort_values("probability", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n--- نتیجه (مرتب از پرریسک به کم‌ریسک) ---")
    print(res[["name", "DTA", "ROA", "LOSS/CAPITAL", "COVERAGE", "probability", "level_fa"]]
          .to_string(index=False))
    print("\nتوزیع سطوح:\n", res["level_fa"].value_counts().to_string())

    base = os.path.splitext(path)[0]
    res.to_csv(base + "_results.csv", index=False, encoding="utf-8-sig")
    res.to_json(base + "_results.json", orient="records", force_ascii=False, indent=2)
    if len(rejected):
        rejected.to_csv(base + "_rejected.csv", index=False, encoding="utf-8-sig")
    dash = build_dashboard(res, base + "_dashboard.html", {
        "title": "داشبورد ریسک ورشکستگی (FIS ممدانی)", "engine": "FIS ممدانی سلسله‌مراتبی",
        "source": os.path.basename(path), "cleaning": report})
    print(f"\nذخیره شد:\n  {dash}   <- داشبورد (در مرورگر باز کنید)\n  {base}_results.csv\n  {base}_results.json"
          + (f"\n  {base}_rejected.csv" if len(rejected) else ""))


# ----------------------------------------------------------------- رابط وب محلی
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
APP_STATE = {"dashboard": None, "csv": None, "json": None, "codal_csv": None}


def _load_codal_symbols():
    symbol_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "input", "codal_symbols.csv")
    symbol_path = os.path.normpath(symbol_path)
    try:
        frame = pd.read_csv(symbol_path, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return []
    for column in frame.columns:
        if norm_key(column) in {"نماد", "symbol"}:
            values = frame[column]
            break
    else:
        values = frame.iloc[:, 0] if len(frame.columns) else pd.Series(dtype=str)
    return list(dict.fromkeys(
        str(value).strip()
        for value in values
        if pd.notna(value) and str(value).strip() and str(value).strip() != "نماد"
    ))


class FISRequestHandler(BaseHTTPRequestHandler):
    def _send(self, body, content_type, status=200, extra_headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for name, value in extra_headers.items():
                self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8", status)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            try:
                ui_path = os.path.join(os.path.dirname(__file__), "assets", "app_ui.html")
                with open(ui_path, "rb") as page:
                    self._send(page.read(), "text/html; charset=utf-8")
            except OSError:
                logging.exception("Could not read app_ui.html")
                self._send("رابط کاربری پیدا نشد.".encode("utf-8"), "text/plain; charset=utf-8", 500)
        elif path == "/api/codal-symbols":
            query = str(urlparse(self.path).query)
            from urllib.parse import parse_qs
            search = str(parse_qs(query).get("q", [""])[0]).strip()
            normalized = norm_key(search) if search else ""
            symbols = _load_codal_symbols()
            if normalized:
                symbols = [symbol for symbol in symbols if normalized in norm_key(symbol)]
            self._send_json({"symbols": symbols[:100]})
        elif path == "/dashboard":
            page = APP_STATE["dashboard"]
            if page is None:
                self._send("هنوز داشبوردی ساخته نشده است.".encode("utf-8"),
                           "text/plain; charset=utf-8", 404)
            else:
                self._send(page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/download/results.csv" and APP_STATE["csv"] is not None:
            self._send(APP_STATE["csv"], "text/csv; charset=utf-8", extra_headers={
                "Content-Disposition": 'attachment; filename="fis_results.csv"'
            })
        elif path == "/download/results.json" and APP_STATE["json"] is not None:
            self._send(APP_STATE["json"], "application/json; charset=utf-8", extra_headers={
                "Content-Disposition": 'attachment; filename="fis_results.json"'
            })
        elif path == "/download/codal.csv" and APP_STATE["codal_csv"] is not None:
            self._send(APP_STATE["codal_csv"], "text/csv; charset=utf-8", extra_headers={
                "Content-Disposition": 'attachment; filename="codal_source_data.csv"'
            })
        elif path == "/favicon.ico":
            self._send(b"", "image/x-icon")
        else:
            self._send("یافت نشد.".encode("utf-8"), "text/plain; charset=utf-8", 404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in {"/api/analyze", "/api/codal"}:
            self._send_json({"error": "مسیر درخواست معتبر نیست."}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "اندازه‌ی درخواست معتبر نیست."}, 400)
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES * 2:
            self._send_json({"error": "حجم فایل باید کمتر از ۲۰ مگابایت باشد."}, 413)
            return
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("ساختار درخواست فایل معتبر نیست.")
            if path == "/api/codal":
                raw_symbols = request.get("symbols", request.get("symbol", ""))
                if isinstance(raw_symbols, list):
                    symbols = [str(item).strip() for item in raw_symbols if str(item).strip()]
                else:
                    symbols_text = str(raw_symbols)
                    symbols = [
                        item.strip()
                        for item in re.split(r"[,،]", symbols_text)
                        if item.strip()
                    ]
                symbols = list(dict.fromkeys(symbols))
                if not symbols or len(symbols) > 20:
                    raise ValueError("حداقل یک و حداکثر ۲۰ نماد بورسی انتخاب کنید.")
                if any(len(symbol) > 24 or any(ch.isspace() for ch in symbol)
                       for symbol in symbols):
                    raise ValueError("هر نماد باید بدون فاصله و حداکثر ۲۴ نویسه باشد.")
                records = []
                for symbol in symbols:
                    records.extend(fetch_annual_data(symbol))
                metadata = {"symbol", "fiscal_year", "source_url", "tracing_no",
                            "report_title", "statement_scope"}
                table = pd.DataFrame([
                    {key: value for key, value in row.items() if key not in metadata}
                    for row in records
                ])
                summary = _publish_analysis(
                    table, f"کدال / {', '.join(symbols)} / سال‌های ۱۴۰۰ تا ۱۴۰۴", records
                )
                self._send_json(summary)
                return

            filename = os.path.basename(str(request.get("filename", "")).replace("\\", "/"))
            extension = os.path.splitext(filename)[1].lower()
            if extension not in {".csv", ".json"}:
                raise ValueError("فقط فایل CSV یا JSON پشتیبانی می‌شود.")
            content = base64.b64decode(request.get("content", ""), validate=True)
            if not content or len(content) > MAX_UPLOAD_BYTES:
                raise ValueError("فایل خالی است یا حجم آن بیشتر از ۲۰ مگابایت است.")
            with tempfile.TemporaryDirectory() as upload_dir:
                upload_path = os.path.join(upload_dir, "upload" + extension)
                with open(upload_path, "wb") as uploaded:
                    uploaded.write(content)
                table = read_table(upload_path)
            summary = _publish_analysis(table, filename)
            self._send_json(summary)
        except CodalImportError as error:
            self._send_json({"error": str(error)}, 502)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as error:
            self._send_json({"error": str(error)}, 400)
        except Exception:
            logging.exception("Unexpected error while processing uploaded data")
            self._send_json({"error": "پردازش فایل با خطای داخلی روبه‌رو شد؛ جزئیات در ترمینال ثبت شد."}, 500)

    def log_message(self, fmt, *args):
        logging.info("%s - %s", self.address_string(), fmt % args)


def launch_app():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = HTTPServer(("127.0.0.1", 0), FISRequestHandler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"FIS application is running: {url}")
    print("Press Ctrl+C to close.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nFIS application closed.")
    finally:
        server.server_close()


def main():
    if len(sys.argv) > 1 and sys.argv[1] != "--app":
        path = ask_path() if sys.argv[1] == "--cli" and len(sys.argv) == 2 else (
            sys.argv[2] if sys.argv[1] == "--cli" else sys.argv[1]
        )
        run_cli(path)
        return
    launch_app()


if __name__ == "__main__":
    main()
