# -*- coding: utf-8 -*-
"""
FIS ممدانی سلسله‌مراتبی برای احتمال ورشکستگی (درماندگی مالی) - بازار ایران
نصب:  pip install numpy scikit-fuzzy matplotlib networkx packaging

ساختار:
  S1: CL/TA , DTA                 -> ریسک اهرمی      (25 قانون)
  S2: EBIT/TA , ROA               -> ریسک سودآوری    (25 قانون)
  S3: ریسک اهرمی , ریسک سودآوری   -> ریسک پایه       (25 قانون)
  S4: ریسک پایه , زیان انباشته/سرمایه (ماده 141) , پوشش بهره -> احتمال ورشکستگی (45 قانون)
مقادیر ورودی خام (ریال) است و نسبت‌ها داخل کد محاسبه می‌شود.
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ تنظیمات
# سطوح ریسک (از کم‌ریسک به پرریسک) - نام داخلی انگلیسی، نمایش فارسی
RISK = ["very_low", "low", "medium", "high", "critical"]
FA = {"very_low": "خیلی کم", "low": "کم", "medium": "متوسط",
      "high": "زیاد", "critical": "بحرانی"}

# دامنه‌ها (قابل کالیبره با داده کدال) -- مراکز مجموعه‌ها به ترتیب صعودی مقدار
SPEC = {
    # نام: (کمینه, بیشینه, مراکز 5 مجموعه, ترتیب ریسک: از مقدار کم به زیاد)
    "CL_TA":  (0.0, 1.2, [0.0, 0.3, 0.6, 0.9, 1.2],      RISK),
    "DTA":    (0.1, 1.3, [0.1, 0.4, 0.7, 1.0, 1.3],      RISK),
    "EBIT_TA": (-0.30, 0.40, [-0.30, -0.10, 0.02, 0.15, 0.40], RISK[::-1]),
    "ROA":    (-0.30, 0.35, [-0.30, -0.10, 0.0, 0.12, 0.35],  RISK[::-1]),
}
# ورودی‌های اضافه با 3 مجموعه
LOSS_RANGE = (0.0, 1.5)      # زیان انباشته / سرمایه ثبتی (0.5 = آستانه ماده 141)
LOSS_TERMS = {"none": [0, 0, 0, 0.25], "moderate": [0, 0.25, 0.25, 0.5], "severe": [0.25, 0.5, 1.5, 1.5]}  # ذوزنقه‌ای؛ آخری شانه‌ی راست
COV_RANGE = (0.0, 10.0)      # EBIT / هزینه مالی
COV_TERMS = {"unable": [0, 0, 0, 1.5], "ok": [0, 1.5, 1.5, 4], "safe": [1.5, 4, 10, 10]}  # ذوزنقه‌ای؛ آخری شانه‌ی راست


def tri_sets(var, centers, names):
    """مجموعه‌های مثلثی هم‌پوشان با شانه در دو سر."""
    n = len(centers)
    for i, name in enumerate(names):
        l = centers[max(i - 1, 0)]
        r = centers[min(i + 1, n - 1)]
        var[name] = fuzz.trimf(var.universe, [l, centers[i], r])


def make_var(name, lo, hi, kind, step=None):
    step = step or (hi - lo) / 400
    u = np.arange(lo, hi + step / 2, step)
    return kind(u, name)


def risk_var(name, kind):
    v = make_var(name, 0, 100, kind, 0.25)
    tri_sets(v, [0, 25, 50, 75, 100], RISK)
    return v


def idx_round(x):
    return int(np.floor(x + 0.5))   # گرد کردن .5 به بالا (محافظه‌کارانه)


# ------------------------------------------------------------------ مدل
class BankruptcyFIS:
    def __init__(self):
        # --- متغیرهای ورودی
        self.v = {}
        for k, (lo, hi, c, order) in SPEC.items():
            var = make_var(k, lo, hi, ctrl.Antecedent)
            names_by_value = order  # نام‌ها از مقدار کم به زیاد
            tri_sets(var, c, names_by_value)
            self.v[k] = var
        self.loss = make_var("LOSS_CAP", *LOSS_RANGE, ctrl.Antecedent)
        for n, abc in LOSS_TERMS.items():
            self.loss[n] = fuzz.trapmf(self.loss.universe, abc)
        self.cov = make_var("COVERAGE", *COV_RANGE, ctrl.Antecedent)
        for n, abc in COV_TERMS.items():
            self.cov[n] = fuzz.trapmf(self.cov.universe, abc)

        # --- متغیرهای میانی/خروجی
        self.lev_out = risk_var("lev_risk", ctrl.Consequent)
        self.lev_in = risk_var("lev_risk", ctrl.Antecedent)
        self.prof_out = risk_var("prof_risk", ctrl.Consequent)
        self.prof_in = risk_var("prof_risk", ctrl.Antecedent)
        self.core_out = risk_var("core_risk", ctrl.Consequent)
        self.core_in = risk_var("core_risk", ctrl.Antecedent)
        self.y = risk_var("bankruptcy", ctrl.Consequent)

        self._build_rules()

    # ایندکس ریسک هر مجموعه (0 کم‌ریسک ... 4 پرریسک)
    @staticmethod
    def _ridx(name):
        return RISK.index(name)

    def _build_rules(self):
        v = self.v
        # S1 : اهرم (DTA وزن بیشتر)
        r1 = []
        for a in RISK:
            for b in RISK:
                o = RISK[idx_round(0.4 * self._ridx(a) + 0.6 * self._ridx(b))]
                r1.append(ctrl.Rule(v["CL_TA"][a] & v["DTA"][b], self.lev_out[o]))
        # S2 : سودآوری (نام مجموعه‌ها همان برچسب ریسک است)
        r2 = []
        for a in RISK:
            for b in RISK:
                o = RISK[idx_round(0.5 * self._ridx(a) + 0.5 * self._ridx(b))]
                r2.append(ctrl.Rule(v["EBIT_TA"][a] & v["ROA"][b], self.prof_out[o]))
        # S3 : ریسک پایه
        r3 = []
        for a in RISK:
            for b in RISK:
                o = RISK[idx_round(0.5 * self._ridx(a) + 0.5 * self._ridx(b))]
                r3.append(ctrl.Rule(self.lev_in[a] & self.prof_in[b], self.core_out[o]))
        # S4 : نهایی - زیان انباشته (ماده 141) و پوشش بهره تعدیل‌کننده‌اند
        loss_adj = {"none": -0.75, "moderate": 0.0, "severe": 0.75}
        cov_adj = {"safe": -0.75, "ok": 0.0, "unable": 0.75}
        r4 = []
        for a in RISK:
            for l in LOSS_TERMS:
                for c in COV_TERMS:
                    x = self._ridx(a) + loss_adj[l] + cov_adj[c]
                    o = int(np.clip(idx_round(x), 0, 4))
                    if l == "severe" and self._ridx(a) >= 3:   # ماده 141 + ریسک بالا
                        o = 4
                    r4.append(ctrl.Rule(self.core_in[a] & self.loss[l] & self.cov[c],
                                        self.y[RISK[o]]))
        self.n_rules = (len(r1), len(r2), len(r3), len(r4))
        self.s1 = ctrl.ControlSystemSimulation(ctrl.ControlSystem(r1))
        self.s2 = ctrl.ControlSystemSimulation(ctrl.ControlSystem(r2))
        self.s3 = ctrl.ControlSystemSimulation(ctrl.ControlSystem(r3))
        self.s4 = ctrl.ControlSystemSimulation(ctrl.ControlSystem(r4))

    # -------------------------------------------------------------- نرمال‌سازی
    @staticmethod
    def ratios(total_assets, current_liabilities, ebit, net_income,
               total_debt, accumulated_loss, registered_capital, interest_expense):
        """ورودی خام (ریال) -> نسبت‌ها. accumulated_loss عدد مثبت است (0 اگر سود انباشته مثبت)."""
        ta = float(total_assets)
        interest = abs(float(interest_expense))
        cov = 10.0 if interest == 0 else max(ebit, 0) / interest
        return {
            "CL_TA": current_liabilities / ta,
            "DTA": total_debt / ta,
            "EBIT_TA": ebit / ta,
            "ROA": net_income / ta,
            "LOSS_CAP": max(accumulated_loss, 0) / registered_capital,
            "COVERAGE": cov,
        }

    @staticmethod
    def _clip(val, lo, hi):
        return float(np.clip(val, lo, hi))

    # -------------------------------------------------------------- استنتاج
    def evaluate_ratios(self, r):
        c = self._clip
        self.s1.input["CL_TA"] = c(r["CL_TA"], *SPEC["CL_TA"][:2])
        self.s1.input["DTA"] = c(r["DTA"], *SPEC["DTA"][:2])
        self.s1.compute()
        lev = self.s1.output["lev_risk"]

        self.s2.input["EBIT_TA"] = c(r["EBIT_TA"], *SPEC["EBIT_TA"][:2])
        self.s2.input["ROA"] = c(r["ROA"], *SPEC["ROA"][:2])
        self.s2.compute()
        prof = self.s2.output["prof_risk"]

        self.s3.input["lev_risk"] = lev
        self.s3.input["prof_risk"] = prof
        self.s3.compute()
        core = self.s3.output["core_risk"]

        self.s4.input["core_risk"] = core
        self.s4.input["LOSS_CAP"] = c(r["LOSS_CAP"], *LOSS_RANGE)
        self.s4.input["COVERAGE"] = c(r["COVERAGE"], *COV_RANGE)
        self.s4.compute()
        y = self.s4.output["bankruptcy"]

        mem = {k: fuzz.interp_membership(self.y.universe, self.y[k].mf, y) for k in RISK}
        level = max(mem, key=mem.get)
        return {"leverage_risk": lev, "profit_risk": prof, "core_risk": core,
                "probability": y, "level": level, "level_fa": FA[level], "memberships": mem}

    def evaluate(self, **raw):
        return self.evaluate_ratios(self.ratios(**raw))


# ------------------------------------------------------------------ نمودارها
def plot_membership(m, path="membership_functions.png"):
    items = [("CL/TA", m.v["CL_TA"]), ("DTA", m.v["DTA"]),
             ("EBIT/TA", m.v["EBIT_TA"]), ("ROA", m.v["ROA"]),
             ("Accumulated loss / Capital", m.loss), ("Interest coverage", m.cov),
             ("Risk (output)", m.y)]
    fig, axes = plt.subplots(4, 2, figsize=(13, 13))
    for ax, (t, var) in zip(axes.ravel(), items):
        for term in var.terms:
            ax.plot(var.universe, var[term].mf, label=term, lw=1.8)
        ax.set_title(t)
        ax.legend(fontsize=7)
        ax.grid(alpha=.3)
    axes.ravel()[-1].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    return path


def plot_surface(m, which="s1", path=None, n=21):
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    cfg = {
        "s1": (m.s1, ("CL_TA", "DTA"), "lev_risk", SPEC["CL_TA"][:2], SPEC["DTA"][:2]),
        "s2": (m.s2, ("EBIT_TA", "ROA"), "prof_risk", SPEC["EBIT_TA"][:2], SPEC["ROA"][:2]),
        "s3": (m.s3, ("lev_risk", "prof_risk"), "core_risk", (0, 100), (0, 100)),
    }[which]
    sim, (a, b), out, ra, rb = cfg
    xs, ys = np.linspace(*ra, n), np.linspace(*rb, n)
    Z = np.zeros((n, n))
    for i, xv in enumerate(xs):
        for j, yv in enumerate(ys):
            sim.input[a], sim.input[b] = xv, yv
            sim.compute()
            Z[j, i] = sim.output[out]
    X, Y = np.meshgrid(xs, ys)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none")
    ax.set_xlabel(a); ax.set_ylabel(b); ax.set_zlabel(out)
    plt.tight_layout()
    path = path or f"surface_{which}.png"
    plt.savefig(path, dpi=130)
    return path


def plot_samples(results, path="sample_results.png"):
    names = list(results)
    vals = [results[k]["probability"] for k in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, vals, color=["#2a9d8f", "#e9c46a", "#e63946"][:len(names)])
    for bar, k in zip(bars, names):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                results[k]["level"], ha="center")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Bankruptcy probability (%)")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    return path


# ------------------------------------------------------------------ نمونه‌ها (میلیارد ریال)
SAMPLES = {
    "Healthy": dict(total_assets=10000, current_liabilities=2500, ebit=1800, net_income=1300,
                    total_debt=3500, accumulated_loss=0, registered_capital=2000,
                    interest_expense=250),
    "Borderline": dict(total_assets=10000, current_liabilities=6000, ebit=300, net_income=60,
                       total_debt=7000, accumulated_loss=600, registered_capital=2000,
                       interest_expense=250),
    "Distressed": dict(total_assets=10000, current_liabilities=10000, ebit=-800, net_income=-1800,
                       total_debt=12000, accumulated_loss=1800, registered_capital=2000,
                       interest_expense=700),
}

if __name__ == "__main__":
    if not matplotlib.get_backend() or matplotlib.get_backend().lower() == "agg":
        pass
    fis = BankruptcyFIS()
    print("تعداد قوانین هر زیرسیستم (S1..S4):", fis.n_rules)
    res = {}
    for name, raw in SAMPLES.items():
        r = fis.evaluate(**raw)
        res[name] = r
        print(f"\n{name}: احتمال ≈ {r['probability']:.1f}%  | سطح: {r['level_fa']} ({r['level']})")
        print(f"   ریسک اهرمی={r['leverage_risk']:.1f}  ریسک سودآوری={r['profit_risk']:.1f}"
              f"  ریسک پایه={r['core_risk']:.1f}")
    plot_membership(fis)
    for s in ("s1", "s2", "s3"):
        plot_surface(fis, s)
    plot_samples(res)
    print("\nنمودارها ذخیره شد (png). برای نمایش مستقیم، plt.show() اضافه کنید.")
