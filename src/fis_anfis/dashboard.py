# -*- coding: utf-8 -*-
"""
تولید داشبورد HTML مستقل (بدون اینترنت و بدون کتابخانه‌ی اضافه) از نتایج FIS / ANFIS
استفاده:  build_dashboard(res_dataframe, "out.html", meta)
ستون‌های لازم res: name, CL/TA, DTA, EBIT/TA, ROA, LOSS/CAPITAL, COVERAGE, probability, level, level_fa
ستون‌های اختیاری: leverage_risk, profit_risk, core_risk, label, expert_probability
"""
import html
import numpy as np
import pandas as pd

LEVELS = ["very_low", "low", "medium", "high", "critical"]
FA = {"very_low": "خیلی کم", "low": "کم", "medium": "متوسط", "high": "زیاد", "critical": "بحرانی"}
COL = {"very_low": "#2a9d8f", "low": "#8ab17d", "medium": "#e9c46a", "high": "#f4a261", "critical": "#e63946"}
ACTION = {
    "very_low": "وضعیت سالم است؛ پایش دوره‌ای (سالانه) کافی است.",
    "low": "ریسک پایین است؛ روند اهرم و سودآوری را هر فصل دنبال کنید.",
    "medium": "منطقه‌ی هشدار؛ ساختار بدهی و سررسیدها و برنامه‌ی بهبود سود باید بررسی شود.",
    "high": "ریسک بالا؛ بررسی عمیق جریان نقد و برنامه‌ی تأمین مالی یا افزایش سرمایه لازم است.",
    "critical": "درماندگی مالی محتمل است؛ اقدام فوری (تجدید ساختار بدهی، افزایش سرمایه، کاهش هزینه) لازم است.",
}


def esc(x):
    return html.escape(str(x))


# ------------------------------------------------------------------ تفسیر
def interpret(r):
    bad, good = [], []
    dta, clta, roa, ebit = r["DTA"], r["CL/TA"], r["ROA"], r["EBIT/TA"]
    loss, cov = r["LOSS/CAPITAL"], r["COVERAGE"]
    if dta >= 1.0:
        bad.append(f"بدهی‌ها از دارایی‌ها بیشتر است (DTA={dta:.2f})")
    elif dta >= 0.8:
        bad.append(f"اهرم مالی بسیار بالا (DTA={dta:.2f})")
    elif dta <= 0.45:
        good.append(f"اهرم پایین (DTA={dta:.2f})")
    if clta >= 0.8:
        bad.append(f"فشار نقدینگی: بدهی جاری {clta:.0%} دارایی‌هاست")
    elif clta <= 0.3:
        good.append("بدهی جاری کم")
    if roa < 0:
        bad.append(f"زیان‌ده (ROA={roa:.1%})")
    elif roa < 0.03:
        bad.append(f"سودآوری ضعیف (ROA={roa:.1%})")
    elif roa >= 0.10:
        good.append(f"سودآوری خوب (ROA={roa:.1%})")
    if ebit < 0:
        bad.append("سود عملیاتی منفی")
    if loss >= 0.5:
        bad.append(f"زیان انباشته {loss:.0%} سرمایه است؛ در محدوده‌ی ماده ۱۴۱ قانون تجارت (آستانه ۵۰٪)")
    elif loss >= 0.25:
        bad.append(f"زیان انباشته {loss:.0%} سرمایه (نزدیک آستانه‌ی ماده ۱۴۱)")
    if cov < 1:
        bad.append("سود عملیاتی هزینه‌ی مالی را پوشش نمی‌دهد")
    elif cov >= 4:
        good.append(f"پوشش بهره‌ی قوی ({min(cov, 10):.1f} برابر)")
    txt = ""
    if bad:
        txt += "نقاط ضعف: " + "؛ ".join(bad) + ". "
    if good:
        txt += "نقاط قوت: " + "؛ ".join(good) + ". "
    if not bad:
        txt = "نشانه‌ی هشدار برجسته‌ای دیده نمی‌شود. " + txt
    return txt + ACTION[r["level"]]


def auc_score(y, p):
    y = np.asarray(y, dtype=float).reshape(-1)
    p = np.asarray(p, dtype=float).reshape(-1)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    pos = int(np.count_nonzero(y == 1))
    neg = int(np.count_nonzero(y == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    rk = np.asarray(pd.Series(p).rank(method="average"), dtype=float)
    pos_ranks = np.asarray(rk[y == 1], dtype=float)
    return float((np.sum(pos_ranks, dtype=float) - pos * (pos + 1) / 2) / (pos * neg))


# ------------------------------------------------------------------ نمودارهای SVG
def scatter_svg(xs, ys, colors, tips, xr, yr, xl, yl, vref=None, href=None, diag=False, w=560, h=380):
    l, r, t, b = 52, 14, 14, 42
    pw, ph = w - l - r, h - t - b
    X = lambda v: l + (v - xr[0]) / (xr[1] - xr[0]) * pw        # noqa
    Y = lambda v: t + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph    # noqa
    s = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" style="max-width:{w}px;direction:ltr">']
    for i in range(6):
        gx = xr[0] + (xr[1] - xr[0]) * i / 5
        gy = yr[0] + (yr[1] - yr[0]) * i / 5
        s.append(f'<line x1="{X(gx):.1f}" y1="{t}" x2="{X(gx):.1f}" y2="{t + ph}" class="grid"/>')
        s.append(f'<line x1="{l}" y1="{Y(gy):.1f}" x2="{l + pw}" y2="{Y(gy):.1f}" class="grid"/>')
        s.append(f'<text x="{X(gx):.1f}" y="{h - 24}" class="tick" text-anchor="middle">{gx:.2g}</text>')
        s.append(f'<text x="{l - 6}" y="{Y(gy) + 4:.1f}" class="tick" text-anchor="end">{gy:.2g}</text>')
    if href is not None and yr[0] <= href <= yr[1]:
        s.append(f'<line x1="{l}" y1="{Y(href):.1f}" x2="{l + pw}" y2="{Y(href):.1f}" class="ref"/>')
    if vref is not None and xr[0] <= vref <= xr[1]:
        s.append(f'<line x1="{X(vref):.1f}" y1="{t}" x2="{X(vref):.1f}" y2="{t + ph}" class="ref"/>')
    if diag:
        s.append(f'<line x1="{X(xr[0]):.1f}" y1="{Y(yr[0]):.1f}" x2="{X(xr[1]):.1f}" y2="{Y(yr[1]):.1f}" class="ref"/>')
    for x, y, c, tip in zip(xs, ys, colors, tips):
        x = min(max(x, xr[0]), xr[1])
        y = min(max(y, yr[0]), yr[1])
        s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6" fill="{c}" fill-opacity=".85" '
                 f'stroke="#fff" stroke-width="1"><title>{esc(tip)}</title></circle>')
    s.append(f'<text x="{l + pw / 2}" y="{h - 6}" class="axl" text-anchor="middle">{esc(xl)}</text>')
    s.append(f'<text x="14" y="{t + ph / 2}" class="axl" text-anchor="middle" '
             f'transform="rotate(-90 14 {t + ph / 2})">{esc(yl)}</text>')
    s.append("</svg>")
    return "".join(s)


def bar_row(label, value, vmax, color, text=None):
    w = 0 if vmax <= 0 else max(0.0, min(100.0, value / vmax * 100))
    return (f'<div class="brow"><span class="blabel">{esc(label)}</span>'
            f'<span class="btrack"><span class="bfill" style="width:{w:.1f}%;background:{color}"></span></span>'
            f'<span class="bval">{esc(text if text is not None else f"{value:.1f}")}</span></div>')


# ------------------------------------------------------------------ قالب
CSS = """
:root{color-scheme:dark;--bg:#0c1222;--card:rgba(22,31,53,.9);--card-soft:rgba(29,41,68,.72);--tx:#edf2ff;--mut:#a4b0ca;--bd:rgba(173,190,225,.14);--grid:rgba(173,190,225,.17);--accent:#8d7cff;--cyan:#51d9d2;--good:#65d6ac}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;min-height:100vh;background:radial-gradient(ellipse at 12% 5%,rgba(108,91,220,.2),transparent 34rem),radial-gradient(ellipse at 88% 20%,rgba(37,180,181,.12),transparent 30rem),var(--bg);color:var(--tx);font-family:Tahoma,"Segoe UI",Vazirmatn,sans-serif;line-height:1.8}
.wrap{max-width:1120px;margin:0 auto;padding:28px 18px 64px}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:16px}
.brand{display:flex;align-items:center;gap:12px;font-weight:700}
.brand-mark{display:grid;place-items:center;width:42px;height:42px;border-radius:14px;color:#0c1222;background:linear-gradient(140deg,var(--cyan),#b3a5ff);box-shadow:0 8px 30px rgba(81,217,210,.2)}
.local-tag{color:var(--good);border:1px solid rgba(101,214,172,.3);background:rgba(101,214,172,.08);border-radius:99px;padding:4px 12px;font-size:.82rem}
.hero{padding:44px 0 28px;max-width:780px}
.eyebrow{color:var(--cyan);font-size:.88rem;font-weight:700}
h1{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.4;margin:6px 0 8px}
h2{font-size:1.08rem;margin:0 0 12px}
.sub{color:var(--mut);font-size:.88rem}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin:8px 0 16px}
.kpi,.card{background:var(--card);border:1px solid var(--bd);border-radius:18px;padding:16px 18px;box-shadow:0 16px 48px rgba(0,0,0,.14);backdrop-filter:blur(16px)}
.kpi{position:relative;overflow:hidden;transition:transform .2s,border-color .2s}
.kpi:before{content:"";position:absolute;inset:0 0 auto;height:2px;background:linear-gradient(90deg,transparent,var(--cyan),var(--accent),transparent);opacity:.85}
.kpi:hover{transform:translateY(-3px);border-color:rgba(81,217,210,.32)}
.kpi .v{font-size:1.7rem;font-weight:700;color:var(--cyan);line-height:1.5}
.kpi .l{color:var(--mut);font-size:.82rem}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:14px;margin-bottom:14px}
.card{margin-bottom:14px}.grid2 .card{margin-bottom:0}
.brow{display:flex;align-items:center;gap:9px;margin:8px 0;font-size:.84rem}
.blabel{width:110px;flex:none;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--mut)}
.btrack{flex:1;background:var(--grid);border-radius:99px;height:12px;overflow:hidden}
.bfill{display:block;height:100%;border-radius:99px;transition:width .5s ease}
.bval{width:70px;flex:none;text-align:left;direction:ltr;color:var(--mut);font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:2px 10px;border-radius:99px;color:#fff;font-size:.78rem;white-space:nowrap}
.summary{border-right:3px solid var(--cyan);background:linear-gradient(120deg,rgba(81,217,210,.07),var(--card) 50%)}
.summary p{margin:.35em 0}
table{width:100%;border-collapse:collapse;font-size:.82rem}
th,td{padding:9px 10px;border-bottom:1px solid var(--bd);text-align:right;vertical-align:top}
th{cursor:pointer;position:sticky;top:0;background:#172139;color:#d9e2f5;white-space:nowrap;transition:color .15s}
th:hover{color:var(--cyan)}
tbody tr{transition:background .15s}tbody tr:hover{background:rgba(141,124,255,.09)}
td.n{direction:ltr;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
.tw{max-height:560px;overflow:auto;border:1px solid var(--bd);border-radius:12px}
input[type=search]{padding:10px 13px;border:1px solid var(--bd);border-radius:11px;background:var(--card-soft);color:var(--tx);width:100%;max-width:380px;margin:0 0 10px;outline:none}
input[type=search]:focus{border-color:var(--cyan);box-shadow:0 0 0 3px rgba(81,217,210,.1)}
input[type=search]::placeholder{color:#8794b1}
.grid line.grid,.grid{stroke:var(--grid)}svg .grid{stroke:var(--grid)}svg .ref{stroke:var(--mut);stroke-dasharray:4 3}
svg .tick{fill:var(--mut);font-size:10px}svg .axl{fill:var(--tx);font-size:11px}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:.8rem;margin:6px 0 12px;color:var(--mut)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-left:5px}
.note{color:var(--mut);font-size:.8rem}
ul{margin:.4em 0;padding-right:20px}li{margin:.25em 0}
details{margin-top:8px;cursor:pointer}details summary{color:var(--cyan)}
.trio{display:flex;flex-direction:column;gap:2px}
@media(max-width:600px){.wrap{padding:18px 12px 40px}.hero{padding:34px 0 20px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.kpi{padding:13px}.kpi .v{font-size:1.4rem}.topbar{align-items:flex-start}.local-tag{font-size:.72rem}.card{padding:14px}.grid2{grid-template-columns:1fr}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;transition-duration:.01ms!important}}
"""

JS = """
function srt(t,i){var tb=t.tBodies[0],rs=[].slice.call(tb.rows),a=t.getAttribute('data-a')!=i+'a';
rs.sort(function(x,y){var u=x.cells[i].getAttribute('data-v')||x.cells[i].innerText,v=y.cells[i].getAttribute('data-v')||y.cells[i].innerText;
var p=parseFloat(u),q=parseFloat(v);if(!isNaN(p)&&!isNaN(q)){return a?p-q:q-p}return a?u.localeCompare(v):v.localeCompare(u)});
rs.forEach(function(r){tb.appendChild(r)});t.setAttribute('data-a',a?i+'a':i+'d')}
function flt(v){v=v.toLowerCase();var rs=document.getElementById('tbl').tBodies[0].rows;
for(var i=0;i<rs.length;i++){rs[i].style.display=rs[i].innerText.toLowerCase().indexOf(v)>-1?'':'none'}}
"""


def build_dashboard(res, path, meta=None):
    meta = meta or {}
    df = res.copy().reset_index(drop=True)
    n = len(df)
    df["interp"] = df.apply(interpret, axis=1)
    counts = df["level"].value_counts().reindex(LEVELS).fillna(0).astype(int)
    hi = int(counts["high"] + counts["critical"])
    n141 = int((df["LOSS/CAPITAL"] >= 0.5).sum())
    ncov = int((df["COVERAGE"] < 1).sum())
    nneg = int((df["ROA"] < 0).sum())
    top3 = df.sort_values("probability", ascending=False).head(3)["name"].tolist()

    # ---- KPI
    k = [(n, "تعداد شرکت"), (f"{df['probability'].mean():.1f}", "میانگین شاخص ریسک"),
         (f"{df['probability'].median():.1f}", "میانه‌ی شاخص ریسک"),
         (f"{hi} ({hi / n:.0%})", "سطح زیاد یا بحرانی"), (n141, "در محدوده‌ی ماده ۱۴۱"),
         (nneg, "شرکت زیان‌ده (ROA منفی)")]
    kpis = "".join(f'<div class="kpi"><div class="v">{esc(v)}</div><div class="l">{esc(l)}</div></div>' for v, l in k)

    # ---- خلاصه‌ی تفسیری
    sm = [f"از {n} شرکت بررسی‌شده، {hi} شرکت ({hi / n:.0%}) در سطح «زیاد» یا «بحرانی» قرار دارند؛ "
          f"میانگین شاخص ریسک {df['probability'].mean():.1f} از ۱۰۰ است."]
    if hi:
        sm.append("پرریسک‌ترین‌ها: " + "، ".join(esc(x) for x in top3) + ".")
    if n141:
        sm.append(f"{n141} شرکت زیان انباشته‌ای برابر یا بیشتر از نصف سرمایه دارند "
                  f"(شرایط ماده ۱۴۱ قانون تجارت؛ لزوماً به معنای انحلال نیست اما مجمع فوق‌العاده الزامی می‌شود).")
    if ncov:
        sm.append(f"{ncov} شرکت سود عملیاتی کمتر از هزینه‌ی مالی دارند و توان پرداخت بهره از محل عملیات را ندارند.")
    if hi == 0:
        sm.append("هیچ شرکتی در محدوده‌ی پرریسک نیست.")
    summary = "".join(f"<p>{s}</p>" for s in sm)

    # ---- معیارها
    metrics = list(meta.get("metrics", []))
    if "label" in df.columns and df["label"].notna().sum() >= 5:
        lab = df.dropna(subset=["label"])
        if set(np.unique(lab["label"])).issubset({0.0, 1.0}):
            a = auc_score(lab["label"], lab["probability"])
            acc = float(((lab["probability"] >= 50) == (lab["label"] == 1)).mean())
            metrics.append(("AUC خروجی نسبت به برچسب‌ها (تمام داده‌ها)", f"{a:.3f}"))
            metrics.append(("دقت با آستانه‌ی ۵۰", f"{acc:.1%}"))
    mhtml = ""
    if metrics:
        metric_note = (
            "اختلاف ممدانی و ANFIS فقط سازگاری دو پیاده‌سازی را می‌سنجد و معیار دقت نیست."
            if "mamdani_probability" in df.columns else
            "اگر مدل روی همین داده آموزش دیده باشد، AUC بالا الزاماً به معنای قدرت پیش‌بینی روی داده‌ی جدید نیست."
        )
        mhtml = ('<div class="card"><h2>معیارهای ارزیابی</h2><ul>' +
                 "".join(f"<li>{esc(a)}: <b>{esc(b)}</b></li>" for a, b in metrics) + "</ul>"
                 f'<p class="note">{esc(metric_note)}</p></div>')

    # ---- توزیع سطوح
    dist = "".join(bar_row(FA[lv], counts[lv], max(counts.max(), 1), COL[lv], f"{counts[lv]} ({counts[lv] / n:.0%})")
                   for lv in LEVELS)
    legend = '<div class="legend">' + "".join(f'<span><i style="background:{COL[lv]}"></i>{FA[lv]}</span>'
                                              for lv in LEVELS) + "</div>"

    # ---- رتبه‌بندی
    top = df.sort_values("probability", ascending=False).head(25)
    rank = "".join(bar_row(r["name"], r["probability"], 100, COL[r["level"]], f'{r["probability"]:.1f}')
                   for _, r in top.iterrows())

    # ---- پراکندگی DTA-ROA
    tips = [f'{r["name"]}: ریسک {r["probability"]:.1f} ({r["level_fa"]}) | DTA={r["DTA"]:.2f} ROA={r["ROA"]:.1%}'
            for _, r in df.iterrows()]
    sc = scatter_svg(df["DTA"], df["ROA"], [COL[x] for x in df["level"]], tips, (0, 1.4), (-0.3, 0.4),
                     "DTA (بدهی به دارایی)", "ROA (بازده دارایی)", vref=1.0, href=0.0)

    # ---- تجزیه‌ی ریسک (اهرم / سودآوری / پایه)
    comp = ""
    if "leverage_risk" in df.columns and "profit_risk" in df.columns:
        rows = []
        for _, r in top.head(10).iterrows():
            tri = bar_row("اهرم", r["leverage_risk"], 100, "#4361ee") + \
                  bar_row("سودآوری", r["profit_risk"], 100, "#f72585") + \
                  (bar_row("نهایی", r["probability"], 100, COL[r["level"]]) if True else "")
            rows.append(f'<div style="margin-bottom:10px"><b>{esc(r["name"])}</b><div class="trio">{tri}</div></div>')
        comp = ('<div class="card"><h2>چه چیزی ریسک را بالا برده؟ (۱۰ شرکت پرریسک)</h2>' + "".join(rows) +
                '<p class="note">اگر ریسک اهرمی بالاست مشکل ساختار بدهی است؛ اگر ریسک سودآوری بالاست مشکل سود است. '
                "ریسک نهایی علاوه بر این دو، زیان انباشته و پوشش بهره را هم می‌بیند.</p></div>")

    # ---- مقایسه خبره / ANFIS
    cmp_ = ""
    if "mamdani_probability" in df.columns:
        tips = [f'{r["name"]}: ممدانی={r["mamdani_probability"]:.1f} → ANFIS={r["probability"]:.1f}'
                for _, r in df.iterrows()]
        comparison = scatter_svg(
            df["mamdani_probability"], df["probability"], [COL[x] for x in df["level"]],
            tips, (0, 100), (0, 100), "ریسک ممدانی", "ریسک ANFIS", diag=True,
        )
        cmp_ = ('<div class="card"><h2>مقایسه‌ی ممدانی و ANFIS</h2>' + comparison +
                '<p class="note">این نمودار سازگاری دو پیاده‌سازی روی ورودی‌های یکسان را نشان می‌دهد، نه دقت پیش‌بینی؛ '
                "برای سنجش دقت به برچسب مستقل و داده‌ی آزمون نیاز است.</p></div>")
    elif "expert_probability" in df.columns:
        tp = [f'{r["name"]}: خبره={r["expert_probability"]:.1f} → ANFIS={r["probability"]:.1f}' for _, r in df.iterrows()]
        sc2 = scatter_svg(df["expert_probability"], df["probability"], [COL[x] for x in df["level"]], tp,
                          (0, 100), (0, 100), "ریسک مدل خبره (قبل از آموزش)", "ریسک ANFIS (بعد از آموزش)", diag=True)
        cmp_ = ('<div class="card"><h2>اثر آموزش: خبره در برابر ANFIS</h2>' + sc2 +
                '<p class="note">نقاط روی خط‌چین یعنی آموزش نظر مدل را عوض نکرده است. نقاط بالای خط یعنی ANFIS '
                "ریسک را بیشتر از خبره دیده و نقاط پایین خط یعنی کمتر.</p></div>")

    # ---- جدول
    has_lab = "label" in df.columns
    has_exp = "expert_probability" in df.columns
    has_mamdani = "mamdani_probability" in df.columns
    head = ["#", "شرکت", "شاخص ریسک", "سطح", "DTA", "بدهی جاری/دارایی", "ROA", "EBIT/دارایی", "زیان انباشته/سرمایه", "پوشش بهره"]
    if has_exp:
        head.append("خبره")
    if has_mamdani:
        head.append("ممدانی")
    if has_lab:
        head.append("برچسب")
    head.append("تفسیر")
    ths = "".join(f'<th onclick="srt(this.closest(\'table\'),{i})">{esc(h)}</th>' for i, h in enumerate(head))
    trs = []
    for i, (_, r) in enumerate(df.sort_values("probability", ascending=False).iterrows(), 1):
        c = [f'<td class="n">{i}</td>', f'<td><b>{esc(r["name"])}</b></td>',
             f'<td class="n" data-v="{r["probability"]:.2f}">{r["probability"]:.1f}</td>',
             f'<td data-v="{LEVELS.index(r["level"])}"><span class="badge" style="background:{COL[r["level"]]}">{esc(r["level_fa"])}</span></td>',
             f'<td class="n">{r["DTA"]:.2f}</td>', f'<td class="n">{r["CL/TA"]:.2f}</td>',
             f'<td class="n">{r["ROA"]:.1%}</td>', f'<td class="n">{r["EBIT/TA"]:.1%}</td>',
             f'<td class="n">{r["LOSS/CAPITAL"]:.0%}</td>', f'<td class="n">{min(r["COVERAGE"], 10):.1f}</td>']
        if has_exp:
            c.append(f'<td class="n">{r["expert_probability"]:.1f}</td>')
        if has_mamdani:
            c.append(f'<td class="n">{r["mamdani_probability"]:.1f}</td>')
        if has_lab:
            v = r["label"]
            c.append(f'<td class="n">{"" if pd.isna(v) else f"{v:g}"}</td>')
        c.append(f'<td style="min-width:320px">{esc(r["interp"])}</td>')
        trs.append("<tr>" + "".join(c) + "</tr>")
    table = (f'<div class="card"><h2>جدول کامل و تفسیر هر شرکت</h2>'
             f'<input type="search" placeholder="جستجوی نام شرکت یا عبارت ..." oninput="flt(this.value)">'
             f'<div class="tw"><table id="tbl"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'
             f'<p class="note">برای مرتب‌سازی روی عنوان ستون کلیک کنید.</p></div>')

    # ---- راهنمای خواندن
    guide = """
<div class="card"><h2>راهنمای خواندن نتایج</h2><ul>
<li><b>شاخص ریسک (۰ تا ۱۰۰)</b> شدت درماندگی مالی را نشان می‌دهد؛ احتمال آماری کالیبره‌شده نیست و حکم قضایی ورشکستگی (ماده ۴۱۲ به بعد قانون تجارت) هم نیست.</li>
<li><b>سطوح:</b> با نزدیک‌ترین مرکز تعیین می‌شوند: خیلی کم (۰ تا ۱۲٫۵)، کم (۱۲٫۵ تا ۳۷٫۵)، متوسط (۳۷٫۵ تا ۶۲٫۵)، زیاد (۶۲٫۵ تا ۸۷٫۵) و بحرانی (۸۷٫۵ تا ۱۰۰). در مرز دقیق، سطح کم‌ریسک‌تر انتخاب می‌شود.</li>
<li><b>DTA</b> نسبت کل بدهی به دارایی؛ بالای ۱ یعنی بدهی از دارایی بیشتر است. <b>ROA</b> سود خالص به دارایی. <b>پوشش بهره</b> سود عملیاتی به هزینه‌ی مالی (کمتر از ۱ یعنی ناتوانی در پرداخت بهره).</li>
<li><b>زیان انباشته/سرمایه ≥ ۵۰٪</b> یعنی ورود به محدوده‌ی ماده ۱۴۱ قانون تجارت.</li>
<li>در نمودار پراکندگی، نقطه‌ی بالا و چپ (DTA کم، ROA زیاد) سالم‌ترین و نقطه‌ی پایین و راست (DTA زیاد، ROA منفی) پرریسک‌ترین حالت است. خط‌چین‌ها DTA=1 و ROA=0 هستند.</li>
<li>تفسیرهای متنی به‌صورت قانون‌محور و خودکار از نسبت‌ها ساخته شده‌اند و جایگزین تحلیل کارشناس نیستند.</li>
</ul></div>"""

    clean = ""
    if meta.get("cleaning"):
        clean = ('<details class="card"><summary><b>گزارش تمیزکاری داده</b></summary><ul>' +
                 "".join(f"<li>{esc(x)}</li>" for x in meta["cleaning"]) + "</ul></details>")
    notes = ""
    if meta.get("notes"):
        notes = '<div class="card"><h2>یادداشت‌های اجرا</h2><ul>' + "".join(f"<li>{esc(x)}</li>" for x in meta["notes"]) + "</ul></div>"

    body = f"""
<div class="wrap">
<header class="topbar">
 <div class="brand"><span class="brand-mark">F</span><span>تحلیل‌گر ریسک مالی</span></div>
 <span class="local-tag">داشبورد تحلیلی</span>
</header>
<section class="hero">
 <div class="eyebrow">گزارش تحلیل فازی</div>
 <h1>{esc(meta.get("title", "داشبورد ریسک ورشکستگی"))}</h1>
 <div class="sub">موتور: {esc(meta.get("engine", "FIS"))} &nbsp;|&nbsp; فایل ورودی: {esc(meta.get("source", ""))}</div>
</section>
<div class="kpis">{kpis}</div>
<div class="card summary"><h2>خلاصه‌ی تفسیری</h2>{summary}</div>
{mhtml}{notes}
<div class="grid2">
 <div class="card"><h2>توزیع سطوح ریسک</h2>{dist}</div>
 <div class="card"><h2>پراکندگی: اهرم در برابر سودآوری</h2>{legend}{sc}</div>
</div>
<div class="grid2">
 <div class="card"><h2>رتبه‌بندی پرریسک‌ترین شرکت‌ها (تا ۲۵ شرکت)</h2>{rank}</div>
 {comp if comp else ""}
</div>
{cmp_}
{table}
{guide}
{clean}
</div>"""
    page = (f'<!DOCTYPE html><html lang="fa" dir="rtl"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{esc(meta.get("title", "داشبورد ریسک ورشکستگی"))}</title><style>{CSS}</style></head>'
            f'<body>{body}<script>{JS}</script></body></html>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
