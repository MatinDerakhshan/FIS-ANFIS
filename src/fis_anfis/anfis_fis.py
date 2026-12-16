# -*- coding: utf-8 -*-
"""
ANFIS سلسله‌مراتبی (Sugeno) برای احتمال ورشکستگی - هم‌ساختار با FIS ممدانی
اجرا:  py -m fis_anfis.anfis_fis
نیاز:  pip install torch pandas numpy scikit-fuzzy matplotlib networkx packaging

رفتار برنامه:
  - فایل CSV/JSON را می‌خواند و با همان تمیزکاری run_fis.py مرتب می‌کند.
  - اگر ستون برچسب (label / distressed / درمانده ...) داشته باشد -> آموزش ANFIS و ذخیره مدل.
  - اگر برچسب نداشته باشد -> ANFIS مقداردهی‌شده با قواعد فرمولی اجرا می‌شود؛ خروجی Sugeno دقیقاً
    با ممدانی برابر نیست و نباید به‌عنوان مدل آموزش‌دیده یا سنجش دقت گزارش شود.
  - اگر آدرس مدل آموزش‌دیده را بدهید -> مدل بارگذاری و پیش‌بینی می‌شود.
"""
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fis_bankruptcy import BankruptcyFIS, SPEC, RISK, FA, LOSS_RANGE, COV_RANGE, idx_round
from .run_fis import read_table, clean, ask_path
from .dashboard import build_dashboard

INPUTS = ["CL_TA", "DTA", "EBIT_TA", "ROA", "LOSS_CAP", "COVERAGE"]
RAW_COLS = ["total_assets", "current_liabilities", "ebit", "net_income", "total_debt",
            "accumulated_loss", "registered_capital", "interest_expense"]


def _soft_clip(x, lo=0.0, hi=100.0, beta=10.0):
    return lo + F.softplus(x - lo, beta=beta) - F.softplus(x - hi, beta=beta)


# ============================================================ تابع عضویت گاوسی (با شانه در دو سر)
class MF(nn.Module):
    """پارامترها در مقیاس نرمال [0,1] نگه‌داری می‌شوند تا نرخ یادگیری برای همه یکسان باشد."""

    def __init__(self, centers, lo, hi):
        super().__init__()
        self.lo, self.rng = float(lo), float(hi - lo)
        c = (np.asarray(centers, float) - lo) / self.rng
        gaps = np.diff(c)
        sig = np.empty_like(c)
        for i in range(len(c)):
            g = []
            if i > 0:
                g.append(gaps[i - 1])
            if i < len(c) - 1:
                g.append(gaps[i])
            sig[i] = 0.42 * np.mean(g)          # هم‌پوشانی مشابه مثلثی ممدانی
        self.c = nn.Parameter(torch.tensor(c, dtype=torch.float32))
        self.s = nn.Parameter(torch.tensor(sig, dtype=torch.float32))

    def forward(self, x):
        xn = ((x - self.lo) / self.rng)[:, None]
        s = self.s.abs().clamp_min(1e-3)
        m = torch.exp(-0.5 * ((xn - self.c) / s) ** 2)
        sh = torch.zeros_like(m, dtype=torch.bool)
        sh[:, 0] = xn[:, 0] < self.c[0]          # شانه‌ی چپ
        sh[:, -1] = xn[:, 0] > self.c[-1]        # شانه‌ی راست
        return torch.where(sh, torch.ones_like(m), m)

    @torch.no_grad()
    def project(self):
        """ترتیب مراکز حفظ شود (مجموعه‌ها جابه‌جا نشوند)."""
        for i in range(1, len(self.c)):
            self.c[i] = torch.maximum(self.c[i], self.c[i - 1] + 0.01)


# ============================================================ بلوک Sugeno مرتبه‌ی اول
class Block(nn.Module):
    def __init__(self, mfs, rule_out, ranges):
        super().__init__()
        self.mfs = nn.ModuleList(mfs)
        self.ranges = ranges
        R, k = rule_out.size, len(mfs)
        self.const = nn.Parameter(torch.tensor(rule_out.flatten() / 100.0, dtype=torch.float32))
        self.lin = nn.Parameter(torch.zeros(R, k))

    def forward(self, xs):
        B = xs[0].shape[0]
        f = None
        for mf, x in zip(self.mfs, xs):
            m = mf(x)
            f = m if f is None else (f.reshape(B, -1, 1) * m.reshape(B, 1, -1)).reshape(B, -1)
        xn = torch.stack([(x - lo) / (hi - lo) for x, (lo, hi) in zip(xs, self.ranges)], 1)
        out_r = 100.0 * (self.const[None, :] + xn @ self.lin.T)
        return (f * out_r).sum(1) / (f.sum(1) + 1e-9)


def rule_tables():
    """مقدار اولیه‌ی نتیجه‌ی قوانین = مرکز خروجی همان قوانین FIS ممدانی."""
    r1 = np.array([[25 * idx_round(0.4 * i + 0.6 * j) for j in range(5)] for i in range(5)], float)
    r2 = np.array([[25 * idx_round(0.5 * (4 - i) + 0.5 * (4 - j)) for j in range(5)]
                   for i in range(5)], float)
    r3 = np.array([[25 * idx_round(0.5 * a + 0.5 * b) for b in range(5)] for a in range(5)], float)
    la, ca = [-0.75, 0.0, 0.75], [0.75, 0.0, -0.75]    # none/moderate/severe ; unable/ok/safe
    r4 = np.zeros((5, 3, 3))
    for a in range(5):
        for l in range(3):
            for c in range(3):
                o = int(np.clip(idx_round(a + la[l] + ca[c]), 0, 4))
                if l == 2 and a >= 3:                  # ماده 141 + ریسک بالا
                    o = 4
                r4[a, l, c] = 25 * o
    return r1, r2, r3, r4


class HierANFIS(nn.Module):
    def __init__(self):
        super().__init__()
        r1, r2, r3, r4 = rule_tables()
        mf = lambda k: MF(SPEC[k][2], SPEC[k][0], SPEC[k][1])          # noqa
        rk = lambda: MF([0, 25, 50, 75, 100], 0, 100)                  # noqa
        rg = lambda k: tuple(SPEC[k][:2])                              # noqa
        self.b1 = Block([mf("CL_TA"), mf("DTA")], r1, [rg("CL_TA"), rg("DTA")])
        self.b2 = Block([mf("EBIT_TA"), mf("ROA")], r2, [rg("EBIT_TA"), rg("ROA")])
        self.b3 = Block([rk(), rk()], r3, [(0, 100), (0, 100)])
        self.b4 = Block([rk(), MF([0, 0.25, 0.5], *LOSS_RANGE), MF([0, 1.5, 4], *COV_RANGE)],
                        r4, [(0, 100), LOSS_RANGE, COV_RANGE])
        self.bounds = [SPEC["CL_TA"][:2], SPEC["DTA"][:2], SPEC["EBIT_TA"][:2],
                       SPEC["ROA"][:2], LOSS_RANGE, COV_RANGE]

    def forward(self, X, detail=False):
        x = [X[:, i].clamp(lo, hi) for i, (lo, hi) in enumerate(self.bounds)]
        lev = _soft_clip(self.b1([x[0], x[1]]))
        prof = _soft_clip(self.b2([x[2], x[3]]))
        core = _soft_clip(self.b3([lev, prof]))
        y = _soft_clip(self.b4([core, x[4], x[5]]))
        return (y, lev, prof, core) if detail else y

    def project(self):
        for m in self.modules():
            if isinstance(m, MF):
                m.project()


# ============================================================ آموزش
def auc_score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = pd.Series(p).rank().values
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def make_loss(y_np):
    binary = set(np.unique(y_np)).issubset({0.0, 1.0})
    if binary:
        pf = y_np.mean()
        positive_weight = 0.5 / max(pf, 1e-3)
        negative_weight = 0.5 / max(1 - pf, 1e-3)

        def fn(out, y):
            p = (out / 100).clamp(1e-4, 1 - 1e-4)
            weights = torch.where(
                y == 1,
                torch.as_tensor(positive_weight, dtype=y.dtype, device=y.device),
                torch.as_tensor(negative_weight, dtype=y.dtype, device=y.device),
            )
            return (-(y * torch.log(p) + (1 - y) * torch.log(1 - p)) * weights).mean()

        return fn, True
    return (lambda out, y: ((out / 100 - y) ** 2).mean()), False


def _split_indices(n, groups=None, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    if groups is not None:
        if len(groups) != n:
            raise ValueError("تعداد گروه‌ها باید با تعداد ردیف‌های داده برابر باشد.")
        group_values = pd.Series(groups)
        if group_values.isna().any() or group_values.astype(str).str.strip().eq("").any():
            raise ValueError("شناسه‌ی گروه برای تقسیم آموزش نباید خالی باشد.")
    if n < 20:
        return idx, None
    if groups is None:
        return idx, None
    group_codes, unique_groups = pd.factorize(groups, sort=False)
    if len(unique_groups) < 2:
        return idx, None
    shuffled_groups = rng.permutation(len(unique_groups))
    n_validation_groups = max(1, int(0.2 * len(unique_groups)))
    validation_groups = shuffled_groups[:n_validation_groups]
    validation_mask = np.isin(group_codes, validation_groups)
    return idx[~validation_mask[idx]], idx[validation_mask[idx]]


def train(model, X, y, epochs=600, lr=0.01, lam=1.0, patience=80, seed=0, verbose=True,
          groups=None):
    torch.manual_seed(seed)
    tr, va = _split_indices(len(y), groups=groups, seed=seed)
    if va is None:
        if len(y) < 20:
            print("هشدار: داده کمتر از ۲۰ ردیف برچسب‌دار است؛ بدون مجموعه‌ی اعتبارسنجی آموزش می‌دهم "
                  "(خطر بیش‌برازش).")
        elif groups is None:
            print("هشدار: شناسه‌ی شرکت/گروه وجود ندارد؛ برای جلوگیری از نشت، بدون مجموعه‌ی اعتبارسنجی "
                  "آموزش می‌دهم.")
        else:
            print("هشدار: فقط یک گروه در داده وجود دارد؛ تقسیم بدون نشت گروهی ممکن نیست و "
                  "بدون مجموعه‌ی اعتبارسنجی آموزش می‌دهم.")
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    loss_fn, binary = make_loss(y[tr])
    p0 = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def reg():
        return lam * sum(((p - q) ** 2).mean() for p, q in zip(model.parameters(), p0))

    def evaluate(ix):
        with torch.no_grad():
            out = model(Xt[ix])
            return loss_fn(out, yt[ix]).item(), out.numpy()

    best, best_state, wait = 1e9, copy.deepcopy(model.state_dict()), 0
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        l = loss_fn(model(Xt[tr]), yt[tr]) + reg()
        l.backward()
        opt.step()
        model.project()
        mon = evaluate(va)[0] if va is not None else evaluate(tr)[0]
        if mon < best - 1e-5:
            best, best_state, wait = mon, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if verbose and ep % 100 == 0:
            print(f"  epoch {ep:4d}  train_loss={l.item():.4f}  monitor={mon:.4f}")
        if wait >= patience:
            if verbose:
                print(f"  توقف زودهنگام در epoch {ep}")
            break
    model.load_state_dict(best_state)
    return tr, va, binary


def report_metrics(tag, y, out, binary, store=None):
    if binary:
        acc = float(((out >= 50) == (y == 1)).mean())
        txt = f"AUC={auc_score(y, out):.3f} ، دقت(آستانه ۵۰)={acc:.3f}"
    else:
        txt = f"RMSE={np.sqrt(np.mean((out / 100 - y) ** 2)):.3f}"
    print(f"  {tag}: {txt}")
    if store is not None:
        store.append((tag.strip(), txt))


# ============================================================ اجرا
def level_of(p):
    return RISK[int(np.clip(np.ceil(p / 25 - 0.5), 0, 4))]


def ratio_matrix(df):
    rows = []
    for _, r in df.iterrows():
        q = BankruptcyFIS.ratios(**{k: r[k] for k in RAW_COLS})
        rows.append([q[k] for k in INPUTS])
    return np.array(rows, float)


def main():
    interactive = len(sys.argv) < 2
    path = ask_path() if interactive else sys.argv[1]
    model_path = (sys.argv[2] if len(sys.argv) > 2 else
                  (input("آدرس مدل آموزش‌دیده (اختیاری، Enter برای رد کردن): ").strip().strip('"')
                   if interactive else ""))
    try:
        df, rejected, report = clean(read_table(path))
    except Exception as e:
        print("خطا:", e)
        sys.exit(1)
    print("\n--- گزارش تمیزکاری ---")
    for line in report:
        print("•", line)
    if df.empty:
        print("هیچ ردیف معتبری نبود.")
        sys.exit(1)

    X = ratio_matrix(df)
    model = HierANFIS()
    with torch.no_grad():
        rule_baseline = model(torch.tensor(X, dtype=torch.float32)).numpy().astype(float)
    mamdani = BankruptcyFIS()
    mamdani_y = np.asarray([
        mamdani.evaluate_ratios(dict(zip(INPUTS, row)))["probability"] for row in X
    ])
    metrics, notes = [], []
    base = os.path.splitext(path)[0]
    has_label = "label" in df.columns and df["label"].notna().sum() > 0
    y_all = df["label"].values.astype(float) if has_label else None
    if has_label and np.nanmax(y_all) > 1:
        y_all = y_all / 100.0
    lab = ~np.isnan(y_all) if has_label else None

    if model_path:
        model.load_state_dict(torch.load(model_path, weights_only=True))
        print(f"\nمدل بارگذاری شد: {model_path}")
        notes.append(f"مدل آموزش‌دیده از فایل بارگذاری شد: {os.path.basename(model_path)}")
    elif has_label and lab.sum() >= 8:
        Xl, yl = X[lab], y_all[lab]
        _, binary = make_loss(yl)
        if binary and (yl.sum() == 0 or yl.sum() == len(yl)):
            print("\nبرچسب‌ها فقط یک کلاس دارند؛ آموزش ممکن نیست. فقط baseline قواعد فرمولی اجرا می‌شود.")
            notes.append("برچسب‌ها فقط یک کلاس داشتند؛ آموزش انجام نشد و ANFIS فقط به‌صورت baseline اجرا شد.")
        else:
            print(f"\nآموزش ANFIS روی {len(yl)} ردیف برچسب‌دار ...")
            with torch.no_grad():
                before = model(torch.tensor(Xl, dtype=torch.float32)).numpy()
            groups = df.loc[lab, "group"].to_numpy() if "group" in df.columns else None
            tr, va, binary = train(model, Xl, yl, groups=groups)
            ev = va if va is not None else tr
            with torch.no_grad():
                after = model(torch.tensor(Xl, dtype=torch.float32)).numpy()
            print("\n--- ارزیابی " + ("(مجموعه‌ی اعتبارسنجی)" if va is not None
                                       else "(روی داده‌ی آموزش)") + " ---")
            where = "مجموعه‌ی اعتبارسنجی" if va is not None else "داده‌ی آموزش (اعتبارسنجی ممکن نبود)"
            report_metrics(f"قبل از آموزش (قواعد فرمولی) - {where}", yl[ev], before[ev], binary, metrics)
            report_metrics(f"بعد از آموزش - {where}", yl[ev], after[ev], binary, metrics)
            notes.append(f"ANFIS روی {len(yl)} ردیف برچسب‌دار آموزش دید ({len(ev)} ردیف برای ارزیابی).")
            if va is None:
                if len(yl) < 20:
                    notes.append("هشدار: کمتر از ۲۰ ردیف برچسب‌دار بود؛ اعتبارسنجی مستقل انجام نشد و خطر بیش‌برازش بالاست.")
                elif groups is None:
                    notes.append("هشدار: شناسه‌ی شرکت/گروه وجود نداشت؛ اعتبارسنجی برای جلوگیری از نشت انجام نشد.")
                else:
                    notes.append("هشدار: فقط یک گروه شرکت وجود داشت؛ اعتبارسنجی بدون نشت گروهی ممکن نبود.")
            torch.save(model.state_dict(), base + "_anfis_model.pt")
            print(f"مدل ذخیره شد: {base}_anfis_model.pt")
    else:
        print("\nبرچسب کافی برای آموزش نیست (حداقل ۸ ردیف برچسب‌دار). "
              "ANFIS مقداردهی‌شده با قواعد فرمولی اجرا می‌شود.")
        notes.append("برچسب کافی برای آموزش نبود؛ این خروجی baseline Sugeno است، نه ANFIS آموزش‌دیده.")

    with torch.no_grad():
        y, lev, prof, core = model(torch.tensor(X, dtype=torch.float32), detail=True)
    y = y.numpy().astype(float)
    lev = lev.numpy().astype(float)
    prof = prof.numpy().astype(float)
    core = core.numpy().astype(float)
    level_agreement = float(np.mean([
        level_of(m) == level_of(a) for m, a in zip(mamdani_y, y)
    ]))
    mamdani_mae = float(np.mean(np.abs(mamdani_y - y)))
    metrics.extend([
        ("میانگین اختلاف مطلق ممدانی و ANFIS (از ۱۰۰)", f"{mamdani_mae:.1f}"),
        ("توافق سطح ریسک ممدانی و ANFIS", f"{level_agreement:.1%}"),
    ])
    notes.append("مقایسه‌ی ممدانی و ANFIS فقط سازگاری دو پیاده‌سازی را می‌سنجد؛ معیار دقت یا اعتبارسنجی پیش‌بینی نیست.")
    res = pd.DataFrame({
        "name": df["name"].values,
        "CL/TA": X[:, 0].round(3), "DTA": X[:, 1].round(3),
        "EBIT/TA": X[:, 2].round(3), "ROA": X[:, 3].round(3),
        "LOSS/CAPITAL": X[:, 4].round(3), "COVERAGE": X[:, 5].round(2),
        "leverage_risk": lev.round(1), "profit_risk": prof.round(1),
        "core_risk": core.round(1),
        "probability": y.round(1),
        "mamdani_probability": mamdani_y.round(1),
        "level": [level_of(v) for v in y],
        "level_fa": [FA[level_of(v)] for v in y],
        "rule_baseline_probability": rule_baseline.round(1),
    })
    if has_label:
        res["label"] = df["label"].values
    res = res.sort_values("probability", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    cols = ["name", "DTA", "ROA", "LOSS/CAPITAL", "COVERAGE",
            "mamdani_probability", "probability", "level_fa"]
    if has_label:
        cols.append("label")
    print("\n--- نتیجه‌ی ANFIS (مرتب از پرریسک به کم‌ریسک) ---")
    print(res[cols].head(40).to_string(index=False))
    if len(res) > 40:
        print(f"... ({len(res) - 40} ردیف دیگر در فایل خروجی)")
    print("\nتوزیع سطوح:\n", res["level_fa"].value_counts().to_string())

    res.to_csv(base + "_anfis_results.csv", index=False, encoding="utf-8-sig")
    res.to_json(base + "_anfis_results.json", orient="records", force_ascii=False, indent=2)
    if len(rejected):
        rejected.to_csv(base + "_rejected.csv", index=False, encoding="utf-8-sig")
    dash = build_dashboard(res, base + "_anfis_dashboard.html", {
        "title": "داشبورد ریسک ورشکستگی (ANFIS)", "engine": "ANFIS سلسله‌مراتبی (Sugeno)",
        "source": os.path.basename(path), "cleaning": report, "metrics": metrics, "notes": notes})
    print(f"\nذخیره شد:\n  {dash}   <- داشبورد (در مرورگر باز کنید)\n  {base}_anfis_results.csv\n  {base}_anfis_results.json")


if __name__ == "__main__":
    main()
