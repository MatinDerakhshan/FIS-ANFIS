# -*- coding: utf-8 -*-
"""
تولید داشبورد HTML مستقل (بدون اینترنت و بدون کتابخانه‌ی اضافه) از نتایج FIS / ANFIS
استفاده:  build_dashboard(res_dataframe, "out.html", meta)
ستون‌های لازم res: name, CL/TA, DTA, EBIT/TA, ROA, LOSS/CAPITAL, COVERAGE, probability, level, level_fa
ستون‌های اختیاری: leverage_risk, profit_risk, core_risk, label, rule_baseline_probability
"""
import html
import numpy as np
import pandas as pd

LEVELS = ["very_low", "low", "medium", "high", "critical"]
FA = {"very_low": "خیلی کم", "low": "کم", "medium": "متوسط", "high": "زیاد", "critical": "بحرانی"}
COL = {"very_low": "#3fd6c6", "low": "#74dcc7", "medium": "#f4be5a", "high": "#ff9b63", "critical": "#ff6b7a"}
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
:root{color-scheme:dark;--bg:#050a18;--ink:#eaf1ff;--mute:#93a1c3;--blue:#4f7cff;--cyan:#27d7f2;--violet:#8b6bff;--gold:#f4be5a;--teal:#3fd6c6;--line:rgba(120,150,255,.2);--glass:rgba(16,26,56,.72);--brand:linear-gradient(110deg,var(--cyan),var(--blue) 30%,var(--violet) 62%,var(--gold));--ease:cubic-bezier(.2,.7,.2,1)}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:92px}
body{margin:0;min-height:100vh;background:var(--bg);color:var(--ink);font-family:"Segoe UI","Noto Sans Arabic","Arial",Tahoma,sans-serif;line-height:1.75;font-feature-settings:"liga" 1,"calt" 1;text-rendering:optimizeLegibility;-webkit-font-smoothing:antialiased;overflow-x:hidden}
button,input{font:inherit}
button,a{-webkit-tap-highlight-color:transparent}
a{color:inherit}
:focus-visible{outline:2px solid var(--gold);outline-offset:3px;border-radius:7px}
.aurora{position:fixed;inset:0;z-index:-1;pointer-events:none;background:radial-gradient(44% 34% at 10% 8%,rgba(79,124,255,.22),transparent 72%),radial-gradient(38% 36% at 92% 23%,rgba(139,107,255,.16),transparent 72%),radial-gradient(42% 34% at 52% 100%,rgba(39,215,242,.1),transparent 72%);animation:drift 20s ease-in-out infinite alternate}
.scroll-progress{position:fixed;z-index:60;inset:0 0 auto;height:3px;transform:scaleX(0);transform-origin:right;background:var(--brand);box-shadow:0 0 14px rgba(39,215,242,.7)}
.wrap{width:min(1160px,100% - 40px);margin:0 auto;padding:18px 0 56px}
.topbar{position:sticky;top:12px;z-index:50;display:flex;align-items:center;justify-content:space-between;gap:18px;padding:9px 14px;border:1px solid var(--line);border-radius:18px;background:rgba(5,10,24,.82);backdrop-filter:blur(18px);box-shadow:0 12px 40px rgba(0,0,0,.2)}
.brand{display:flex;align-items:center;gap:10px;flex:none;text-decoration:none;font-weight:700;line-height:1.3}
.brand-mark{display:grid;place-items:center;width:38px;height:38px;border-radius:13px;color:#071021;background:linear-gradient(140deg,var(--cyan),var(--blue) 58%,var(--gold));box-shadow:0 8px 28px rgba(39,215,242,.2)}
.brand-copy small{display:block;color:var(--mute);font-size:.72rem;font-weight:400}
.nav-links{display:flex;align-items:center;gap:clamp(10px,2vw,26px);list-style:none;margin:0 auto;padding:0}
.nav-links a{position:relative;color:var(--mute);font-size:.86rem;text-decoration:none;white-space:nowrap;transition:color .2s}
.nav-links a:hover,.nav-links a.active{color:var(--ink)}
.nav-links a.active:after{position:absolute;content:"";height:2px;inset:auto 0 -7px;background:var(--brand);border-radius:2px}
.nav-tools{display:flex;align-items:center;gap:8px}
.local-tag,.motion-toggle,.menu-toggle{display:inline-flex;align-items:center;justify-content:center;gap:8px;border:1px solid var(--line);border-radius:99px;padding:6px 12px;background:rgba(16,26,56,.66);color:var(--ink);font-size:.78rem;white-space:nowrap}
.local-tag{color:var(--teal);border-color:rgba(63,214,198,.28);background:rgba(63,214,198,.08)}
.motion-toggle,.menu-toggle{cursor:pointer;transition:border-color .2s,transform .2s}
.motion-toggle:hover,.menu-toggle:hover{border-color:var(--gold);transform:translateY(-1px)}
.motion-toggle i{width:8px;height:8px;border-radius:50%;background:var(--cyan);box-shadow:0 0 10px var(--cyan)}
.menu-toggle{display:none;width:38px;height:38px;padding:0;border-radius:12px}
.menu-toggle span{width:16px;height:2px;background:currentColor;border-radius:2px;box-shadow:0 5px currentColor,0 -5px currentColor}
.hero{display:grid;grid-template-columns:1.05fr .95fr;align-items:center;gap:clamp(28px,5vw,68px);padding:clamp(48px,8vw,96px) 0 34px;scroll-margin-top:96px}
.hero-copy{min-width:0}
.chip{display:inline-flex;align-items:center;gap:9px;margin-bottom:16px;padding:6px 13px;border:1px solid var(--line);border-radius:99px;background:var(--glass);color:var(--cyan);font-size:.82rem}
.chip i{width:8px;height:8px;border-radius:50%;background:var(--cyan);box-shadow:0 0 12px var(--cyan)}
.eyebrow{display:flex;align-items:center;gap:9px;color:var(--cyan);font-size:.82rem;font-weight:700;letter-spacing:.02em}
.eyebrow:before{content:"";width:22px;height:2px;border-radius:2px;background:var(--brand)}
h1,h2,h3,p{margin-top:0}
h1{margin:8px 0 12px;font-size:clamp(2rem,4.2vw,3.8rem);line-height:1.2;letter-spacing:-.04em}
h1 .gradient{background:var(--brand);-webkit-background-clip:text;background-clip:text;color:transparent}
h2{margin-bottom:6px;font-size:clamp(1.15rem,2vw,1.45rem);line-height:1.4;letter-spacing:-.015em}
h3{margin-bottom:8px;font-size:1rem}
.sub{color:var(--mute);font-size:.91rem}
.hero .sub{max-width:57ch;margin-bottom:18px;font-size:1rem}
.hero-meta{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:20px}
.hero-meta span{padding:4px 10px;border:1px solid var(--line);border-radius:99px;background:rgba(79,124,255,.08);color:#bfcef1;font-size:.76rem}
.actions{display:flex;flex-wrap:wrap;gap:10px}
.btn{display:inline-flex;align-items:center;justify-content:center;min-height:42px;padding:8px 17px;border-radius:14px;text-decoration:none;font-size:.86rem;font-weight:700;transition:transform .25s var(--ease),box-shadow .25s}
.btn:hover{transform:translateY(-2px)}
.btn-primary{background:var(--brand);color:#071021;box-shadow:0 10px 30px rgba(79,124,255,.28)}
.btn-secondary{border:1px solid var(--line);background:rgba(16,26,56,.66);color:var(--ink)}
.hero-panel,.card,.kpi{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:20px;background:var(--glass);backdrop-filter:blur(16px);box-shadow:0 18px 55px rgba(0,0,0,.18)}
.hero-panel{padding:22px}
.hero-panel:before,.kpi:before{position:absolute;content:"";inset:0 0 auto;height:2px;background:var(--brand);opacity:.8}
.panel-top{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:20px}
.panel-top b{font-size:.92rem}
.panel-top span{color:var(--mute);font-size:.74rem}
.signal{display:grid;grid-template-columns:102px 1fr;align-items:center;gap:18px;margin-bottom:18px}
.score-ring{display:grid;place-items:center;width:102px;aspect-ratio:1;border-radius:50%;background:conic-gradient(var(--cyan) var(--score-angle),rgba(120,150,255,.12) 0);position:relative}
.score-ring:before{position:absolute;content:"";inset:7px;border-radius:50%;background:#0b1430}
.score-ring span{position:relative;z-index:1;text-align:center;font-size:1.48rem;font-weight:800;line-height:1.15}
.score-ring small{display:block;color:var(--mute);font-size:.62rem;font-weight:400}
.signal-copy b{display:block;font-size:.94rem}
.signal-copy span{color:var(--mute);font-size:.79rem}
.pipeline{display:grid;gap:8px}
.pipeline-step{display:grid;grid-template-columns:34px 1fr auto;align-items:center;gap:10px;padding:9px 11px;border:1px solid rgba(120,150,255,.15);border-radius:13px;background:rgba(5,10,24,.36)}
.pipeline-step+.pipeline-step{position:relative}
.pipeline-step+.pipeline-step:before{position:absolute;content:"";width:1px;height:9px;inset:-9px auto auto 27px;background:linear-gradient(var(--cyan),var(--violet))}
.step-icon{display:grid;place-items:center;width:32px;height:32px;border:1px solid var(--line);border-radius:10px;background:linear-gradient(135deg,rgba(79,124,255,.25),rgba(39,215,242,.09));color:var(--cyan);font-size:.68rem;font-weight:700}
.pipeline-step b{display:block;font-size:.82rem}
.pipeline-step small{display:block;color:var(--mute);font-size:.7rem}
.step-state{color:var(--teal);font-size:.7rem}
.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:11px;margin:8px 0 26px}
.kpi{min-height:102px;padding:14px 15px;transition:transform .25s var(--ease),border-color .25s}
.kpi:hover{transform:translateY(-3px);border-color:rgba(139,170,255,.48)}
.kpi .v{display:block;margin-bottom:4px;color:var(--cyan);font-size:clamp(1.24rem,2vw,1.7rem);font-weight:800;line-height:1.4;font-variant-numeric:tabular-nums}
.kpi:nth-child(3n+2) .v{color:#a995ff}.kpi:nth-child(3n) .v{color:var(--gold)}
.kpi .l{display:block;color:var(--mute);font-size:.74rem;line-height:1.45}
.section{margin:38px 0;scroll-margin-top:96px}
.section-head{display:flex;align-items:end;justify-content:space-between;gap:18px;margin-bottom:14px}
.section-head .sub{max-width:58ch;margin:4px 0 0}
.section-index{flex:none;color:rgba(147,161,195,.34);font-size:2rem;font-weight:800;line-height:1}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.card{padding:19px 21px}
.card h2{margin-bottom:12px}
.card h3{margin-bottom:4px}
.summary{height:100%;border-right:2px solid var(--cyan);background:linear-gradient(115deg,rgba(39,215,242,.08),rgba(16,26,56,.72) 58%)}
.summary p{margin:.35em 0;color:#c3d0ee;font-size:.87rem}
.summary p:first-of-type{color:var(--ink)}
.metric-list{display:grid;gap:9px;margin:0;padding:0;list-style:none}
.metric-list li{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-bottom:1px solid rgba(120,150,255,.12);font-size:.84rem}
.metric-list li:last-child{border:0}
.metric-list b{color:var(--cyan);direction:ltr;font-variant-numeric:tabular-nums}
.grid2 .card{min-width:0}
.brow{display:flex;align-items:center;gap:10px;margin:11px 0;font-size:.81rem}
.blabel{width:112px;flex:none;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#c3d0ee}
.btrack{flex:1;min-width:25px;height:9px;overflow:hidden;border-radius:99px;background:rgba(120,150,255,.14)}
.bfill{display:block;height:100%;border-radius:99px;background-image:var(--brand);transition:width .6s var(--ease)}
.bval{width:76px;flex:none;text-align:left;direction:ltr;color:var(--mute);font-size:.75rem;font-variant-numeric:tabular-nums}
.rank-item{display:flex;align-items:center;gap:8px}
.rank-item>.brow{flex:1;min-width:0}
.rank-item .rank-number{display:grid;place-items:center;width:22px;height:22px;flex:none;border:1px solid var(--line);border-radius:7px;color:var(--gold);font-size:.67rem}
.badge{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border:1px solid rgba(255,255,255,.16);border-radius:99px;color:#08101f;font-size:.74rem;font-weight:700;white-space:nowrap}
.legend{display:flex;flex-wrap:wrap;gap:10px 14px;margin:3px 0 10px;color:var(--mute);font-size:.76rem}
.legend i{display:inline-block;width:9px;height:9px;margin-left:5px;border-radius:50%;vertical-align:middle}
svg[role=img]{display:block;width:100%;height:auto;max-width:560px;margin:0 auto;overflow:visible}
svg .grid{stroke:rgba(147,161,195,.17);stroke-width:1}
svg .ref{stroke:rgba(244,190,90,.7);stroke-width:1.2;stroke-dasharray:5 5}
svg .tick{fill:var(--mute);font-size:10px}
svg .axl{fill:var(--ink);font-size:11px}
.ranking .brow{margin:13px 0}
.rank-name{display:flex;align-items:center;gap:8px;min-width:0}
.rank-number{display:grid;place-items:center;width:22px;height:22px;flex:none;border:1px solid var(--line);border-radius:7px;color:var(--gold);font-size:.67rem}
.rank-name .blabel{width:140px}
.trio{display:flex;flex-direction:column;gap:3px}
.compare-note,.note{margin:10px 0 0;color:var(--mute);font-size:.77rem}
.table-tools{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-bottom:10px}
.table-tools .sub{margin:0;font-size:.79rem}
input[type=search]{width:min(100%,340px);padding:9px 12px;border:1px solid var(--line);border-radius:12px;outline:0;background:rgba(5,10,24,.56);color:var(--ink);font-size:.84rem}
input[type=search]:focus{border-color:var(--cyan);box-shadow:0 0 0 3px rgba(39,215,242,.12)}
input[type=search]::placeholder{color:#8291b5}
.tw{max-height:590px;overflow:auto;border:1px solid rgba(120,150,255,.15);border-radius:13px;scrollbar-color:rgba(79,124,255,.5) transparent}
table{width:100%;min-width:1120px;border-collapse:collapse;font-size:.78rem}
th,td{padding:10px 11px;border-bottom:1px solid rgba(120,150,255,.12);text-align:right;vertical-align:top}
th{position:sticky;top:0;z-index:2;background:#111b38;color:#d9e2f5;cursor:pointer;white-space:nowrap;transition:color .15s}
th:hover{color:var(--cyan)}
tbody tr{transition:background .16s}
tbody tr:hover{background:rgba(79,124,255,.1)}
td.n{direction:ltr;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
.summary p,.note,.metric-list li{line-height:1.65}
.guide-list{margin:0;padding-right:20px;color:#c3d0ee;font-size:.84rem}
.guide-list li{margin:.55em 0}
details.card{margin-top:12px}
details summary{color:var(--cyan);cursor:pointer;font-weight:700}
.footer{margin-top:42px;padding:17px 0;border-top:1px solid var(--line);color:var(--mute);font-size:.76rem}
.footer b{color:var(--ink)}
.calm *, .calm *::before, .calm *::after{animation-duration:.01ms!important;transition-duration:.01ms!important}
@keyframes drift{to{transform:translate3d(-2%,1%,0) scale(1.05)}}
@media(max-width:1000px){.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}.hero{gap:28px}.nav-links{gap:12px}.nav-links a{font-size:.78rem}}
@media(max-width:760px){.wrap{width:min(100% - 28px,620px);padding-top:10px}.topbar{top:8px;padding:8px 10px}.brand-mark{width:34px;height:34px}.brand-copy small{display:none}.menu-toggle{display:inline-flex}.nav-links{position:absolute;top:calc(100% + 8px);right:0;left:0;display:none;align-items:stretch;gap:0;margin:0;padding:7px 14px;border:1px solid var(--line);border-radius:15px;background:rgba(5,10,24,.96);box-shadow:0 14px 36px rgba(0,0,0,.28)}.nav-links.open{display:flex;flex-direction:column}.nav-links a{display:block;padding:9px 4px;font-size:.88rem}.nav-links a.active:after{inset:auto 0 3px auto;width:22px}.local-tag{display:none}.hero{grid-template-columns:1fr;gap:20px;padding:46px 0 22px}.hero-panel{padding:17px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.kpi{min-height:90px;padding:12px}.grid2{grid-template-columns:1fr}.section{margin:30px 0}.section-head{align-items:start}.section-index{font-size:1.5rem}.card{padding:16px}.table-tools{align-items:stretch;flex-direction:column}.table-tools input{width:100%;max-width:none}.rank-name .blabel{width:130px}}
@media(max-width:420px){.wrap{width:calc(100% - 22px)}.motion-toggle{width:36px;height:36px;padding:0}.motion-toggle .motion-label{display:none}.signal{grid-template-columns:82px 1fr;gap:13px}.score-ring{width:82px}.score-ring span{font-size:1.2rem}.pipeline-step{grid-template-columns:30px 1fr auto;padding:8px}.step-icon{width:28px;height:28px}.kpi .l{font-size:.69rem}.blabel{width:90px}.bval{width:66px}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important}}
"""

JS = """
function srt(t,i){var tb=t.tBodies[0],rs=[].slice.call(tb.rows),a=t.getAttribute('data-a')!=i+'a';
rs.sort(function(x,y){var u=x.cells[i].getAttribute('data-v')||x.cells[i].innerText,v=y.cells[i].getAttribute('data-v')||y.cells[i].innerText;
var p=parseFloat(u),q=parseFloat(v);if(!isNaN(p)&&!isNaN(q)){return a?p-q:q-p}return a?u.localeCompare(v,'fa'):v.localeCompare(u,'fa')});
rs.forEach(function(r){tb.appendChild(r)});t.setAttribute('data-a',a?i+'a':i+'d')}
function flt(v){v=v.toLocaleLowerCase('fa');var rs=document.getElementById('tbl').tBodies[0].rows;
for(var i=0;i<rs.length;i++){rs[i].style.display=rs[i].innerText.toLocaleLowerCase('fa').indexOf(v)>-1?'':'none'}}
(()=>{var root=document.documentElement,btn=document.getElementById('motion-toggle'),menu=document.getElementById('menu-toggle'),links=document.getElementById('nav-links');
var calm=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;
try{calm=localStorage.getItem('fis-motion')==='off'||calm}catch(e){}
function setMotion(value){calm=value;root.classList.toggle('calm',calm);btn.setAttribute('aria-pressed',String(!calm));btn.querySelector('.motion-label').textContent=calm?'حرکت خاموش':'حرکت روشن';btn.setAttribute('aria-label',calm?'روشن کردن حرکت':'خاموش کردن حرکت');try{localStorage.setItem('fis-motion',calm?'off':'on')}catch(e){}}
setMotion(calm);btn.addEventListener('click',()=>setMotion(!calm));
menu.addEventListener('click',()=>{var open=links.classList.toggle('open');menu.setAttribute('aria-expanded',String(open))});
links.addEventListener('click',e=>{if(e.target.closest('a')){links.classList.remove('open');menu.setAttribute('aria-expanded','false')}});
document.addEventListener('keydown',e=>{if(e.key==='Escape'){links.classList.remove('open');menu.setAttribute('aria-expanded','false')}});
var sections=[].slice.call(document.querySelectorAll('[data-section]')),nav=[].slice.call(links.querySelectorAll('a'));
if('IntersectionObserver'in window){var io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)nav.forEach(a=>a.classList.toggle('active',a.hash==='#'+e.target.id))}),{rootMargin:'-25% 0px -65% 0px'});sections.forEach(s=>io.observe(s))}
var progress=document.getElementById('scroll-progress'),busy=false;
function onScroll(){if(busy)return;busy=true;requestAnimationFrame(()=>{var max=root.scrollHeight-innerHeight;progress.style.transform='scaleX('+(max>0?scrollY/max:0)+')';busy=false})}
addEventListener('scroll',onScroll,{passive:true});onScroll()})();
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
    k = [(n, "ردیف تحلیل‌شده"), (f"{df['probability'].mean():.1f}", "میانگین شاخص ریسک"),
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
    rank = "".join(
        f'<div class="rank-item"><span class="rank-number">{i:02d}</span>'
        f'{bar_row(r["name"], r["probability"], 100, COL[r["level"]], f"{r["probability"]:.1f}")}</div>'
        for i, (_, r) in enumerate(top.iterrows(), 1)
    )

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

    # ---- مقایسه baseline قواعد / ANFIS
    cmp_ = ""
    baseline_col = ("rule_baseline_probability" if "rule_baseline_probability" in df.columns
                    else "expert_probability" if "expert_probability" in df.columns else None)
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
    elif baseline_col is not None:
        tp = [f'{r["name"]}: مقدار اولیه={r[baseline_col]:.1f} → ANFIS={r["probability"]:.1f}'
              for _, r in df.iterrows()]
        sc2 = scatter_svg(df[baseline_col], df["probability"], [COL[x] for x in df["level"]], tp,
                          (0, 100), (0, 100), "ریسک اولیه‌ی قواعد فرمولی", "ریسک ANFIS", diag=True)
        cmp_ = ('<div class="card"><h2>اثر آموزش بر مقدار اولیه‌ی قواعد فرمولی</h2>' + sc2 +
                '<p class="note">نقاط روی خط‌چین یعنی آموزش مقدار مدل را تغییر نداده است. این مقایسه '
                "نشان‌دهنده‌ی دقت پیش‌بینی یا اجماع خبره نیست.</p></div>")

    # ---- جدول
    has_lab = "label" in df.columns
    has_baseline = baseline_col is not None
    has_mamdani = "mamdani_probability" in df.columns
    head = ["#", "شرکت", "شاخص ریسک", "سطح", "DTA", "بدهی جاری/دارایی", "ROA", "EBIT/دارایی", "زیان انباشته/سرمایه", "پوشش بهره"]
    if has_baseline:
        head.append("مقدار اولیه‌ی قواعد")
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
        if has_baseline:
            c.append(f'<td class="n">{r[baseline_col]:.1f}</td>')
        if has_mamdani:
            c.append(f'<td class="n">{r["mamdani_probability"]:.1f}</td>')
        if has_lab:
            v = r["label"]
            c.append(f'<td class="n">{"" if pd.isna(v) else f"{v:g}"}</td>')
        c.append(f'<td style="min-width:320px">{esc(r["interp"])}</td>')
        trs.append("<tr>" + "".join(c) + "</tr>")
    table = (f'<div class="card"><div class="table-tools"><div><h2>فهرست شرکت‌ها</h2>'
             f'<p class="sub">برای مرتب‌سازی روی عنوان ستون بزنید؛ جست‌وجو در همه‌ی ستون‌ها انجام می‌شود.</p></div>'
             f'<input type="search" placeholder="جست‌وجوی شرکت یا نسبت..." aria-label="جست‌وجو در جدول شرکت‌ها" '
             f'oninput="flt(this.value)"></div>'
             f'<div class="tw"><table id="tbl"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'
             f'<p class="note">شاخص ریسک، احتمال آماری کالیبره‌شده نیست.</p></div>')

    # ---- راهنمای خواندن
    guide = """
<div class="card"><h2>راهنمای خواندن نتایج</h2><ul class="guide-list">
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

    mean_risk = float(df["probability"].mean())
    hero_summary = (
        f"در این گزارش {n} ردیف مالی بررسی شده است. "
        f"{hi} ردیف در سطح ریسک زیاد یا بحرانی قرار دارند."
    )
    body = f"""
<div class="aurora" aria-hidden="true"></div>
<div class="scroll-progress" id="scroll-progress" aria-hidden="true"></div>
<div class="wrap">
<header class="topbar">
 <a class="brand" href="#overview" aria-label="رفتن به ابتدای داشبورد">
  <span class="brand-mark" aria-hidden="true"><svg viewBox="0 0 32 32" width="25" height="25"><polygon points="16,2 28,9 28,23 16,30 4,23 4,9" fill="none" stroke="currentColor" stroke-width="2"/><polygon points="16,9 22,12.5 22,19.5 16,23 10,19.5 10,12.5" fill="currentColor"/></svg></span>
  <span class="brand-copy">تحلیل‌گر ریسک مالی<small>سامانه‌ی تحلیل فازی و ANFIS</small></span>
 </a>
 <nav aria-label="ناوبری داشبورد">
  <ul class="nav-links" id="nav-links">
   <li><a href="#overview" class="active">نمای کلی</a></li><li><a href="#signals">سیگنال‌ها</a></li>
   <li><a href="#watchlist">اولویت بررسی</a></li><li><a href="#companies">شرکت‌ها</a></li><li><a href="#notes">راهنما</a></li>
  </ul>
 </nav>
 <div class="nav-tools">
  <span class="local-tag">داشبورد تحلیلی</span>
  <button class="motion-toggle" id="motion-toggle" type="button" aria-pressed="true" aria-label="خاموش کردن حرکت">
   <i aria-hidden="true"></i><span class="motion-label">حرکت روشن</span>
  </button>
  <button class="menu-toggle" id="menu-toggle" type="button" aria-label="باز کردن منو" aria-expanded="false" aria-controls="nav-links"><span></span></button>
 </div>
</header>
<main>
<section class="hero" id="overview" data-section>
 <div class="hero-copy">
  <div class="chip"><i aria-hidden="true"></i>تحلیل صورت‌های مالی · گزارش ریسک</div>
  <div class="eyebrow">از داده تا تصمیم</div>
  <h1>{esc(meta.get("title", "داشبورد ریسک ورشکستگی"))}<br><span class="gradient">تصویر روشن‌تر از ریسک مالی</span></h1>
  <p class="sub">{esc(hero_summary)} این شاخص برای غربالگری است؛ احتمال کالیبره‌شده یا حکم ورشکستگی نیست.</p>
  <div class="hero-meta"><span>موتور: {esc(meta.get("engine", "FIS"))}</span><span>منبع: {esc(meta.get("source", "داده‌ی ورودی"))}</span></div>
  <div class="actions"><a class="btn btn-primary" href="#companies">مشاهده‌ی شرکت‌ها ↓</a><a class="btn btn-secondary" href="#signals">رفتن به سیگنال‌های ریسک</a></div>
 </div>
 <aside class="hero-panel" aria-label="خلاصه‌ی مسیر تحلیل">
  <div class="panel-top"><b>مسیر تبدیل داده به بینش</b><span>تحلیل مرحله‌به‌مرحله</span></div>
  <div class="signal">
   <div class="score-ring" role="img" aria-label="میانگین شاخص ریسک {mean_risk:.1f} از ۱۰۰" style="--score-angle:{mean_risk * 3.6:.1f}deg">
    <span>{mean_risk:.1f}<small>از ۱۰۰</small></span>
   </div>
   <div class="signal-copy"><b>میانگین شاخص ریسک</b><span>خلاصه‌ای از وضعیت کل نمونه؛ برای تفسیر، توزیع و نسبت‌ها را هم ببینید.</span></div>
  </div>
  <div class="pipeline">
   <div class="pipeline-step"><span class="step-icon">۰۱</span><span><b>صورت‌های مالی</b><small>CODAL، CSV یا JSON</small></span><span class="step-state">ورودی</span></div>
   <div class="pipeline-step"><span class="step-icon">۰۲</span><span><b>نسبت‌های مالی</b><small>DTA، ROA، پوشش بهره و زیان انباشته</small></span><span class="step-state">تحلیل</span></div>
   <div class="pipeline-step"><span class="step-icon">۰۳</span><span><b>استنتاج فازی</b><small>{esc(meta.get("engine", "FIS"))}</small></span><span class="step-state">مدل</span></div>
   <div class="pipeline-step"><span class="step-icon">۰۴</span><span><b>اولویت بررسی</b><small>شاخص و تفسیر برای بررسی انسانی</small></span><span class="step-state">بینش</span></div>
  </div>
 </aside>
</section>
<section class="kpis" aria-label="شاخص‌های کلیدی">{kpis}</section>
<section class="section" id="signals" data-section>
 <div class="section-head"><div><div class="eyebrow">نمای وضعیت</div><h2>سیگنال‌های کلیدی ریسک</h2><p class="sub">توزیع سطح ریسک و جایگاه شرکت‌ها را کنار هم بخوانید؛ شاخص به‌تنهایی نتیجه‌ی قطعی نیست.</p></div><span class="section-index">۰۱</span></div>
 <div class="card summary"><h2>خلاصه‌ی تفسیری</h2>{summary}</div>
 <div class="grid2">
  <div class="card"><h2>توزیع سطوح ریسک</h2>{legend}{dist}</div>
  <div class="card"><h2>اهرم مالی در برابر سودآوری</h2><p class="sub">هر نقطه نماینده‌ی یک شرکت است؛ خط‌ها DTA=1 و ROA=0 را نشان می‌دهند.</p>{sc}</div>
 </div>
</section>
<section class="section" id="watchlist" data-section>
 <div class="section-head"><div><div class="eyebrow">تمرکز برای بررسی</div><h2>کدام شرکت‌ها را زودتر ببینیم؟</h2><p class="sub">رتبه‌بندی بر مبنای شاخص مدل است و باید در کنار داده‌ی اصلی و توضیحات صورت مالی بررسی شود.</p></div><span class="section-index">۰۲</span></div>
 <div class="grid2">
  <div class="card ranking"><h2>بالاترین شاخص‌ها · تا ۲۵ ردیف</h2>{rank}</div>
  {comp if comp else '<div class="card summary"><h2>چطور ریسک را بخوانیم؟</h2><p>برای هر شرکت، اهرم مالی، سودآوری، پوشش هزینه‌ی مالی و زیان انباشته را با هم بررسی کنید. سطوح بالا فقط اولویت بررسی را مشخص می‌کنند.</p></div>'}
 </div>
 {f'<div class="section comparison">{cmp_}</div>' if cmp_ else ''}
 {mhtml}
 {notes}
</section>
<section class="section" id="companies" data-section>
 <div class="section-head"><div><div class="eyebrow">جزئیات قابل جست‌وجو</div><h2>فهرست شرکت‌ها و نسبت‌ها</h2><p class="sub">ردیف‌ها بر اساس شاخص ریسک مرتب شده‌اند؛ برای دیدن مقدار دقیق‌تر، جدول را افقی پیمایش کنید.</p></div><span class="section-index">۰۳</span></div>
 {table}
</section>
<section class="section" id="notes" data-section>
 <div class="section-head"><div><div class="eyebrow">روش و محدودیت‌ها</div><h2>تفسیر آگاهانه‌ی خروجی</h2><p class="sub">این داشبورد ابزار غربالگری است، نه جایگزین تحلیل مالی یا تصمیم متخصص.</p></div><span class="section-index">۰۴</span></div>
 {guide}
 {clean}
 <div class="footer"><b>یادآوری:</b> امتیاز ۰ تا ۱۰۰ شاخص ریسک است، نه احتمال آماری کالیبره‌شده. تصمیم نهایی نیازمند بررسی انسانی و داده‌ی زمینه‌ای شرکت است.</div>
</section>
</main>
</div>"""
    page = (f'<!DOCTYPE html><html lang="fa" dir="rtl"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">'
            f'<meta http-equiv="Pragma" content="no-cache">'
            f'<meta http-equiv="Expires" content="0">'
            f'<title>{esc(meta.get("title", "داشبورد ریسک ورشکستگی"))}</title><style>{CSS}</style></head>'
            f'<body>{body}<script>{JS}</script></body></html>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
