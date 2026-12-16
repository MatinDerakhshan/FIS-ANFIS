# سامانه‌ی تحلیل ریسک مالی FIS / ANFIS

ابزاری برای تحلیل صورت‌های مالی شرکت‌ها و نمایش **شاخص ریسک درماندگی مالی** با سیستم فازی ممدانی (FIS) و مدل ANFIS. رابط برنامه فارسی و راست‌چین است و در مرورگر باز می‌شود.

> خروجی مدل یک شاخص تحلیلی است؛ احتمال آماری کالیبره‌شده، حکم ورشکستگی یا توصیه‌ی سرمایه‌گذاری نیست. نتایج را پیش از هر تصمیمی با صورت‌های مالی اصلی بررسی کنید.

## امکانات

- بارگذاری فایل‌های CSV و JSON و دریافت نتایج و داشبورد
- دریافت صورت‌های مالی سالانه‌ی حسابرسی‌شده از کدال برای سال‌های ۱۴۰۰ تا ۱۴۰۴
- انتخاب نماد از فهرست جست‌وجو و مشاهده‌ی لینک گزارش منبع
- اجرای تحلیل با FIS ممدانی یا ANFIS
- ذخیره و مشاهده‌ی داشبوردهای HTML مستقل

## اجرا در ویندوز

به Python و اتصال اینترنت برای دریافت داده از کدال نیاز دارید. در PowerShell، از پوشه‌ی پروژه:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-fuzzy matplotlib networkx packaging
```

پس از نصب وابستگی‌ها، برنامه را اجرا کنید:

```powershell
.\run_fis.bat
```

برنامه در مرورگر همین رایانه باز می‌شود. پنجره‌ی ترمینال را تا پایان استفاده باز نگه دارید. برای دریافت مستقیم از کدال، `curl` نیز باید در دسترس باشد؛ پاسخ ۴۲۹ از کدال یعنی سرویس موقتاً تعداد درخواست‌ها را محدود کرده است.

## اجرا با فرمان

برای اجرای FIS روی یک فایل:

```powershell
$env:PYTHONPATH = "src"
py -m fis_anfis.run_fis --cli "مسیر\فایل.csv"
```

برای اجرای ANFIS، ابتدا PyTorch را نصب کنید:

```powershell
python -m pip install torch
$env:PYTHONPATH = "src"
py -m fis_anfis.anfis_fis
```

برنامه مسیر فایل CSV یا JSON را می‌پرسد و نتایج را کنار فایل ورودی ذخیره می‌کند.

## نمونه‌ها و مستندات

- فایل نمونه برای آزمایش: [`data/input/demo_labeled.csv`](data/input/demo_labeled.csv)
- فهرست نمادهای قابل جست‌وجوی کدال: [`data/input/codal_symbols.csv`](data/input/codal_symbols.csv)
- داشبوردهای نمونه: [`reports/dashboards/`](reports/dashboards/)
- راهنمای منطق مدل، ورودی‌ها و تفسیر خروجی: [`docs/handbook.md`](docs/handbook.md)

## آزمون‌ها

```powershell
$env:PYTHONPATH = "src"
py -m unittest discover -s tests
```

## وضعیت میزبانی

نسخه‌ی فعلی یک برنامه‌ی Python محلی است و هنوز به‌صورت سرویس آنلاین میزبانی نمی‌شود. GitHub Pages فقط فایل‌های ایستای HTML را نمایش می‌دهد و به‌تنهایی امکان اجرای پردازش Python، بارگذاری فایل یا دریافت زنده از کدال را ندارد.
