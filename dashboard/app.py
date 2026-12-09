"""Football market-efficiency dashboard.

    pip install streamlit plotly
    PYTHONPATH=src python scripts/build_dashboard_data.py all   # once, builds data/dashboard/
    streamlit run dashboard/app.py

Seasons 2016/17-2022/23 (pre-match, big-5 leagues) and Premier League 2022/23
(in-play). The 2023/24+ holdout is not used anywhere in this app.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sportsq.implied import implied

ROOT = Path(__file__).resolve().parents[1]
# Full local data (includes Betfair's raw in-play prices, licensed for personal use)
# if it exists; otherwise the published subset in dashboard/data (hosted app).
FULL = ROOT / "data/dashboard"
DATA = FULL if (FULL / "prematch.csv").exists() else Path(__file__).resolve().parent / "data"
PUBLIC = DATA != FULL
LEAGUE_NAMES = {"E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}
COL = {"market": "#1f4e79", "model": "#d9822b", "goals": "#8c8c8c", "actual": "#2e8b57"}

st.set_page_config(page_title="Football markets vs models", page_icon=":material/sports_soccer:", layout="wide", initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ look and feel
LIGHT_BLUE = "#e6f1fb"
pio.templates["trading"] = pio.templates["plotly_white"]
pio.templates["trading"].layout.update(paper_bgcolor="rgba(255,255,255,0.92)",
                                       plot_bgcolor="rgba(255,255,255,0)",
                                       font=dict(color="#0e2a47"))
pio.templates.default = "trading"

# a faint football pitch drawn in the page background
PITCH = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='600' height='390' "
         "viewBox='0 0 600 390'><g fill='none' stroke='%231f4e79' stroke-opacity='0.07' stroke-width='3'>"
         "<rect x='10' y='10' width='580' height='370'/><line x1='300' y1='10' x2='300' y2='380'/>"
         "<circle cx='300' cy='195' r='55'/><rect x='10' y='105' width='90' height='180'/>"
         "<rect x='500' y='105' width='90' height='180'/><rect x='10' y='155' width='30' height='80'/>"
         "<rect x='560' y='155' width='30' height='80'/></g></svg>")
st.markdown(f"""
<style>
.stApp {{ background-color: {LIGHT_BLUE};
          background-image: url("{PITCH}"); background-repeat: no-repeat;
          background-position: right 2rem bottom 2rem; background-size: 520px; }}
[data-testid="stMetric"] {{ background: white; border-radius: 12px; padding: 12px 16px;
          border-left: 5px solid #1f4e79; box-shadow: 0 1px 4px rgba(14,42,71,0.10); }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background: rgba(255,255,255,0.65); border-radius: 10px 10px 0 0;
          padding: 6px 14px; }}
.ticker {{ overflow: hidden; white-space: nowrap; background: #0e2a47; color: #9fd3ff;
          border-radius: 8px; padding: 5px 0; margin-bottom: 14px; font-family: monospace; font-size: 0.9rem; }}
.ticker span {{ display: inline-block; padding-left: 100%; animation: scroll 45s linear infinite; }}
.ticker b.up {{ color: #5ee08a; }} .ticker b.down {{ color: #ff7a7a; }}
@keyframes scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-100%); }} }}
</style>
""", unsafe_allow_html=True)
st.markdown(
    "<div style='display:flex;align-items:baseline;gap:12px;margin-bottom:-0.6rem'>"
    "<span style='font-size:1.05rem;font-weight:600;color:#0e2a47'>Di Liu</span>"
    "<a href='https://github.com/liudi23' target='_blank' style='color:#1f4e79;font-size:0.95rem'>"
    "github.com/liudi23</a></div>", unsafe_allow_html=True)
st.title(":material/sports_soccer: Football markets vs models :material/candlestick_chart:")
st.caption("Can a statistical model beat the betting market? Pre-match and in-play, "
           "against Pinnacle and Betfair prices.")
st.markdown("""
<div class="ticker"><span>
  EXAMPLE QUOTE: ARS v CHE &nbsp; BACK <b class="up">2.10</b> / LAY <b class="down">2.12</b> &nbsp;│&nbsp;
  1X2 &nbsp; H 45.4% · D 28.1% · A 26.5% &nbsp;│&nbsp;
  O/U 2.5 &nbsp; OVER <b class="up">1.95</b> / UNDER <b class="down">1.98</b> &nbsp;│&nbsp;
  90+3' &nbsp; IN-PLAY &nbsp;│&nbsp;
  CLV <b class="up">+0.09%</b> &nbsp;│&nbsp;
  MODEL − MARKET RPS <b class="down">+0.0059</b> &nbsp;│&nbsp;
  BIG-5 LEAGUES 2016/17 – 2022/23 &nbsp;│&nbsp;
  MARGIN 4.8% → FAIR ODDS 2.20 · 3.56 · 3.77
</span></div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def rps(P, y):
    """Ranked probability score per match. P: (n,3) home/draw/away, y: 0/1/2."""
    Y = np.eye(3)[y]
    c = np.cumsum(P - Y, axis=1)[:, :2]
    return (c ** 2).sum(1) / 2


def enc(result):
    return pd.Series(result).map({"H": 0, "D": 1, "A": 2}).to_numpy()


@st.cache_data
def load(name, folder=None, **kw):
    f = (Path(folder) if folder else DATA) / name
    return pd.read_csv(f, **kw) if f.exists() else None


@st.cache_data
def boot_ci(x, groups, n=1000, seed=0):
    """95% CI of a mean, resampling whole groups (weeks)."""
    s = pd.Series(x).groupby(groups)
    sums, cnt = s.sum().to_numpy(), s.size().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    b = sums[idx].sum(1) / cnt[idx].sum(1)
    return np.percentile(b, [2.5, 97.5])


pre = load("prematch.csv", parse_dates=["date"])
if pre is None and DATA == FULL:
    DATA, PUBLIC = Path(__file__).resolve().parent / "data", True
    pre = load("prematch.csv", parse_dates=["date"])
if pre is None:
    st.error("No dashboard data. Run:  PYTHONPATH=src python scripts/build_dashboard_data.py all")
    st.stop()
pre["y"] = enc(pre.result)
for k, cols in (("mkt", ["mkt_h", "mkt_d", "mkt_a"]), ("model", ["model_h", "model_d", "model_a"]),
                ("dc", ["dc_h", "dc_d", "dc_a"])):
    pre[f"rps_{k}"] = rps(pre[cols].to_numpy(), pre.y.to_numpy())
pre["week"] = pre.date.dt.to_period("W").astype(str)

# ------------------------------------------------------------------ filter bar
with st.container(border=True):
    c1, c2 = st.columns([3, 2])
    leagues = c1.multiselect("Leagues", list(LEAGUE_NAMES), default=list(LEAGUE_NAMES),
                             format_func=LEAGUE_NAMES.get)
    split = c2.radio("Seasons", ["validation (2019/20-2022/23)", "development (2016/17-2018/19)", "both"],
                     horizontal=True)
    sel = pre[pre.league.isin(leagues)]
    if not split.startswith("both"):
        sel = sel[sel.split == split.split()[0]]
    st.caption(f"{len(sel):,} matches selected. Market = Pinnacle closing odds, margin removed (Shin). "
               "Model = Dixon–Coles on 50% goals + 50% shot-based xG proxy, refitted weekly on past matches only.")
if sel.empty:
    st.warning("No matches for these filters.")
    st.stop()

tabs = st.tabs(["Overview", "Over time", "Team explorer", "Backtest", "In-play",
                "Feature importance", "Market efficiency", "Infrastructure"])

# ------------------------------------------------------------------ 1 overview
with tabs[0]:
    st.header("Can a model beat the betting market?")
    st.write("Short answer: **no**. The market's probabilities are more accurate than every model "
             "we built, before and during matches. Shot data makes our model better, but the gap stays.")
    c = st.columns(4)
    m_mkt, m_mod, m_dc = sel.rps_mkt.mean(), sel.rps_model.mean(), sel.rps_dc.mean()
    c[0].metric("Market RPS", f"{m_mkt:.4f}")
    c[1].metric("Best model RPS", f"{m_mod:.4f}", f"{m_mod - m_mkt:+.4f} vs market", delta_color="inverse")
    c[2].metric("Goals-only model RPS", f"{m_dc:.4f}", f"{m_dc - m_mkt:+.4f} vs market", delta_color="inverse")
    dist = 50 * np.abs(sel[["model_h", "model_d", "model_a"]].to_numpy()
                       - sel[["mkt_h", "mkt_d", "mkt_a"]].to_numpy()).sum(1).mean()
    c[3].metric("Avg distance model ↔ market", f"{dist:.1f} pts")
    st.caption("RPS = ranked probability score: 0 is a perfect forecast, lower is better. "
               "Distance = how many probability points the model would have to move to match the market.")

    rows = []
    for name, col in (("Market (Pinnacle close)", "rps_mkt"), ("Best model (goals + shot proxy)", "rps_model"),
                      ("Goals-only Dixon–Coles", "rps_dc")):
        lo, hi = boot_ci(sel[col].to_numpy(), sel.week.to_numpy())
        rows.append({"forecast": name, "RPS": sel[col].mean(), "95% CI low": lo, "95% CI high": hi})
    for a, b, lab in (("rps_model", "rps_mkt", "Best model − market (paired)"),
                      ("rps_model", "rps_dc", "Best model − goals-only (paired)")):
        d = (sel[a] - sel[b]).to_numpy()
        lo, hi = boot_ci(d, sel.week.to_numpy())
        rows.append({"forecast": lab, "RPS": d.mean(), "95% CI low": lo, "95% CI high": hi})
    fmt = st.column_config.NumberColumn(format="%.5f")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"RPS": fmt, "95% CI low": fmt, "95% CI high": fmt})
    st.markdown("""
- **Paired differences are the right test:** both forecasts are scored on the same matches, so shared
  luck cancels. A CI entirely above 0 means the model is reliably worse than the market.
- **Shot data helps** (second paired row below 0), closing about a fifth of the gap.
- **In play** the live Betfair market also beats every model at every minute (see *In-play*).
- **Alternative data** (weather, crowd-free games, popular clubs) is already priced in (see *Market efficiency*).
""")

# ------------------------------------------------------------------ 2 over time
with tabs[1]:
    st.header("Forecast accuracy over time")
    win = st.slider("Rolling window (matches)", 200, 2000, 760, 20)
    s = sel.sort_values("date")
    fig = go.Figure()
    for k, lab, col in (("rps_mkt", "Market", COL["market"]), ("rps_model", "Best model", COL["model"]),
                        ("rps_dc", "Goals-only model", COL["goals"])):
        fig.add_trace(go.Scatter(x=s.date, y=s[k].rolling(win, min_periods=win // 2).mean(),
                                 name=lab, line=dict(color=col)))
    fig.update_layout(yaxis_title=f"RPS, rolling {win} matches (lower is better)", height=380,
                      margin=dict(t=20), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

    d = (s.rps_model - s.rps_mkt).cumsum()
    fig = go.Figure(go.Scatter(x=s.date, y=d, line=dict(color=COL["model"]), name="model − market"))
    fig.add_hline(y=0, line_dash="dot")
    fig.update_layout(yaxis_title="Cumulative RPS: model minus market", height=300, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.caption("A line that keeps rising means the market is better match after match, not just in a few seasons.")

    st.subheader("Predicted vs actual, by month")
    out = st.selectbox("Outcome", ["home win", "draw", "away win"])
    k = {"home win": ("h", 0), "draw": ("d", 1), "away win": ("a", 2)}[out]
    mth = s.assign(m=s.date.dt.to_period("M").dt.to_timestamp(), act=(s.y == k[1]).astype(float))
    g = mth.groupby("m").agg(model=(f"model_{k[0]}", "mean"), market=(f"mkt_{k[0]}", "mean"),
                             actual=("act", "mean"), n=("act", "size")).reset_index()
    g = g[g.n >= 30]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.m, y=g.actual, mode="markers", name="actual rate",
                             marker=dict(color=COL["actual"], size=7),
                             error_y=dict(array=1.96 * np.sqrt(g.actual * (1 - g.actual) / g.n), thickness=1)))
    fig.add_trace(go.Scatter(x=g.m, y=g.market, name="market", line=dict(color=COL["market"])))
    fig.add_trace(go.Scatter(x=g.m, y=g.model, name="model", line=dict(color=COL["model"], dash="dash")))
    fig.update_layout(yaxis_title=f"P({out})", height=360, margin=dict(t=20), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Calibration")
    bins = np.linspace(0, 1, 11)
    fig = go.Figure()
    for col, lab, c_ in ((f"mkt_{k[0]}", "market", COL["market"]), (f"model_{k[0]}", "model", COL["model"])):
        b = pd.cut(s[col], bins)
        t = s.assign(b=b, act=(s.y == k[1]).astype(float)).groupby("b", observed=True).agg(
            p=(col, "mean"), act=("act", "mean"), n=("act", "size"))
        t = t[t.n >= 30]
        fig.add_trace(go.Scatter(x=t.p, y=t.act, mode="lines+markers", name=lab, line=dict(color=c_)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect", line=dict(dash="dot", color="grey")))
    fig.update_layout(xaxis_title="forecast probability", yaxis_title="observed frequency", height=380,
                      margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 3 team explorer
with tabs[2]:
    st.header("Team explorer: model vs market vs result, match by match")
    lg = st.selectbox("League", leagues or list(LEAGUE_NAMES), format_func=LEAGUE_NAMES.get)
    teams = sorted(set(pre[pre.league == lg].home))
    team = st.selectbox("Team", teams, index=teams.index("Arsenal") if "Arsenal" in teams else 0)
    t = pre[(pre.league == lg) & ((pre.home == team) | (pre.away == team))].sort_values("date").copy()
    is_h = t.home == team
    t["p_mkt"] = np.where(is_h, t.mkt_h, t.mkt_a)
    t["p_model"] = np.where(is_h, t.model_h, t.model_a)
    t["won"] = np.where(is_h, t.result == "H", t.result == "A").astype(int)
    t["opp"] = np.where(is_h, "v " + t.away, "@ " + t.home)
    t["score"] = np.where(is_h, t.hg.astype(str) + "-" + t.ag.astype(str), t.ag.astype(str) + "-" + t.hg.astype(str))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t.date, y=t.p_mkt, name="market P(win)", line=dict(color=COL["market"]),
                             text=t.opp + " " + t.score, hovertemplate="%{x|%d %b %Y} %{text}<br>%{y:.2f}"))
    fig.add_trace(go.Scatter(x=t.date, y=t.p_model, name="model P(win)", line=dict(color=COL["model"], dash="dash")))
    fig.add_trace(go.Scatter(x=t.date, y=t.won.rolling(10, min_periods=5).mean(), name="actual win rate (last 10)",
                             line=dict(color=COL["actual"], width=1)))
    fig.add_trace(go.Scatter(x=t.date, y=t.won * 1.03 - 0.015, mode="markers", name="result (1 = win)",
                             marker=dict(color=np.where(t.won == 1, COL["actual"], "#c0392b"), size=4)))
    fig.update_layout(yaxis_title="probability", height=420, margin=dict(t=20), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    c = st.columns(3)
    c[0].metric("Matches", len(t))
    c[1].metric("Win rate", f"{t.won.mean():.0%}")
    c[2].metric("Avg P(win): market / model", f"{t.p_mkt.mean():.2f} / {t.p_model.mean():.2f}")

# ------------------------------------------------------------------ 4 backtest
with tabs[3]:
    st.header("Backtest: betting the model against the market")
    st.write("Bet on the outcome with the largest expected value when the model thinks the early "
             "Pinnacle price is too generous. Bets are settled on real results; **closing line value** "
             "(did the price move our way by kick-off?) is the less noisy measure of edge.")
    c = st.columns(4)
    which = c[0].selectbox("Model", ["Best model", "Goals-only model"])
    thr = c[1].slider("Minimum edge (EV)", 0.0, 0.20, 0.05, 0.01)
    stake = c[2].selectbox("Staking", ["flat £1", "¼ Kelly (bank £100)"])
    shrink = c[3].slider("Shrink model toward market", 0.0, 1.0, 0.0, 0.1,
                         help="0 = raw model; 0.5 = average of model and market")
    pref = "model" if which == "Best model" else "dc"
    b = sel.dropna(subset=["open_h", "open_d", "open_a", "close_h", "close_d", "close_a"]).sort_values("date").copy()
    P = (1 - shrink) * b[[f"{pref}_h", f"{pref}_d", f"{pref}_a"]].to_numpy() + \
        shrink * b[["mkt_h", "mkt_d", "mkt_a"]].to_numpy()
    O = b[["open_h", "open_d", "open_a"]].to_numpy(float)
    C = b[["close_h", "close_d", "close_a"]].to_numpy(float)
    ev = P * O - 1
    j = ev.argmax(1)
    r = np.arange(len(b))
    bet = ev[r, j] > thr
    fair_close = 1.0 / implied(C, "shin")                # margin-free closing probabilities -> fair odds
    fcl = fair_close[r, j][bet]
    o, cl, p_, y = O[r, j][bet], C[r, j][bet], P[r, j][bet], (b.y.to_numpy() == j)[bet]
    dates = b.date.to_numpy()[bet]
    if bet.sum() == 0:
        st.info("No bets at this threshold.")
    else:
        if stake.startswith("flat"):
            st_ = np.ones(bet.sum())
            pnl = np.where(y, o - 1, -1.0)
            bank = np.cumsum(pnl)                        # profit in units of £1 stakes
        else:
            bank_v, pnl, st_ = 100.0, [], []
            for oi, pi, yi in zip(o, p_, y):
                f = max(0.0, (pi * oi - 1) / (oi - 1)) * 0.25
                s_ = min(f, 0.02) * bank_v
                g = s_ * (oi - 1) if yi else -s_
                bank_v += g; pnl.append(g); st_.append(s_)
            pnl, st_ = np.array(pnl), np.array(st_)
            bank = 100 + np.cumsum(pnl)
        flat = stake.startswith("flat")
        start = 0.0 if flat else 100.0
        clv = o / fcl - 1                                 # fair-close CLV (Shin-devigged)
        roi = pnl.sum() / st_.sum()
        boots = np.random.default_rng(0).integers(0, len(pnl), (1000, len(pnl)))
        roi_ci = np.percentile(pnl[boots].sum(1) / st_[boots].sum(1), [2.5, 97.5])
        dd = np.max(np.maximum.accumulate(np.r_[start, bank])[1:] - bank)
        m = st.columns(5)
        m[0].metric("Bets", f"{bet.sum():,}")
        m[1].metric("ROI", f"{roi:+.1%}", f"95% CI {roi_ci[0]:+.1%} to {roi_ci[1]:+.1%}", delta_color="off")
        m[2].metric("Mean fair-close CLV", f"{clv.mean():+.2%}",
                    f"beat fair close {np.mean(clv > 0):.0%} of bets",
                    delta_color="off",
                    help="Edge against the margin-free (Shin) closing price. Negative means the "
                         "price moved away from our bet by kick-off after the margin.")
        m[3].metric("Total profit (£1 stakes)" if flat else "Final bank (from £100)",
                    (f"-£{-bank[-1]:.0f}" if bank[-1] < 0 else f"+£{bank[-1]:.0f}") if flat else f"£{bank[-1]:.0f}")
        m[4].metric("Max drawdown", f"£{dd:.0f}")
        fig = go.Figure(go.Scatter(x=dates, y=bank, line=dict(color=COL["model"]), name="bank"))
        fig.add_hline(y=start, line_dash="dot")
        fig.update_layout(yaxis_title="cumulative profit (£, £1 stakes)" if flat else "bank (£)",
                          height=360, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        fig = go.Figure(go.Histogram(x=clv * 100, nbinsx=60, marker_color=COL["market"]))
        fig.add_vline(x=0, line_dash="dot")
        fig.update_layout(xaxis_title="closing line value per bet (%)", height=260, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.caption("'Early price' is football-data's opening snapshot (usually the Friday before), not the true "
                   "opening line. No stake limits or account restrictions are modelled. Mean CLV near zero means "
                   "the price did not move our way on average: no evidence of edge, whatever the ROI says.")

# ------------------------------------------------------------------ 5 in-play
with tabs[4]:
    st.header("In-play: live Betfair prices vs our in-play model (Premier League 2022/23)")
    ip = None if PUBLIC else load("inplay_paths.csv")
    if ip is None:
        acc = load("inplay_accuracy.csv")
        st.info("Public version: Betfair's historical prices are licensed for personal use, so match-by-match "
                "price paths are shown only in the local version. Below: accuracy over all 370 matches.")
        if acc is not None:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=acc.bin, y=acc.rps_mkt, name="market (Betfair)", marker_color=COL["market"]))
            fig.add_trace(go.Bar(x=acc.bin, y=acc.rps_m3, name="model", marker_color=COL["model"]))
            fig.update_layout(barmode="group", yaxis_title="mean RPS (lower is better)", height=360, margin=dict(t=20))
            st.plotly_chart(fig, width="stretch")
            st.caption("Snapshots in the 3 minutes after a goal are excluded (the market is suspended and its last "
                       "traded price is stale). The model's kick-off prices are fitted to the market's, so the two "
                       "start level; the market then pulls ahead because it also sees red cards, injuries, "
                       "momentum and announced added time.")
    else:
        ip["match"] = ip.date + "  " + ip.home + " v " + ip.away + "  (" + ip.FTHG.astype(str) + "-" + ip.FTAG.astype(str) + ")"
        names = list(dict.fromkeys(ip.match))
        mname = st.selectbox("Match", names, index=0)
        g = ip[ip.match == mname].copy()
        p1_end = g.loc[g.period == 1, "minute"].max()
        g["x"] = np.where(g.period == 1, g.minute, g.minute + max(p1_end - 45, 0) + 1)
        fig = go.Figure()
        for k, lab, col in (("h", "home", "#1f4e79"), ("d", "draw", "#8c8c8c"), ("a", "away", "#c0392b")):
            fig.add_trace(go.Scatter(x=g.x, y=g[f"mkt_{k}"], name=f"market {lab}", line=dict(color=col)))
            fig.add_trace(go.Scatter(x=g.x, y=g[f"m3_{k}"], name=f"model {lab}", line=dict(color=col, dash="dash")))
        gl = g[(g.hg + g.ag).diff() > 0]
        for _, r_ in gl.iterrows():
            fig.add_vline(x=r_.x, line_dash="dot", line_color="green",
                          annotation_text=f"{int(r_.hg)}-{int(r_.ag)}", annotation_position="top")
        fig.update_layout(xaxis_title="minute (first-half stoppage time kept in order)", yaxis_title="probability",
                          height=430, margin=dict(t=30), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Model = Poisson goals with minute-by-minute rates and realistic stoppage time (Step 3), "
                   "anchored so its kick-off prices equal the market's; it then updates only from the score "
                   "and the clock. Green lines mark goals.")

        st.subheader("Accuracy by minute, all 370 matches")
        ip = ip[~(ip.since_goal < 3)].copy()       # market suspended / stale just after goals
        ip["bin"] = pd.cut(np.where(ip.period == 1, ip.minute.clip(upper=45), 45 + (ip.minute - 45).clip(lower=0, upper=50)),
                           [-1, 0, 15, 30, 45, 60, 75, 85, 200],
                           labels=["kick-off", "1-15", "16-30", "31-45+", "46-60", "61-75", "76-85", "86-90+"])
        yy = np.select([ip.FTHG > ip.FTAG, ip.FTHG == ip.FTAG], [0, 1], 2)
        ip["rps_mkt"] = rps(ip[["mkt_h", "mkt_d", "mkt_a"]].to_numpy(), yy)
        ip["rps_m3"] = rps(ip[["m3_h", "m3_d", "m3_a"]].to_numpy(), yy)
        t = ip.groupby("bin", observed=True)[["rps_mkt", "rps_m3"]].mean().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=t.bin.astype(str), y=t.rps_mkt, name="market", marker_color=COL["market"]))
        fig.add_trace(go.Bar(x=t.bin.astype(str), y=t.rps_m3, name="model", marker_color=COL["model"]))
        fig.update_layout(barmode="group", yaxis_title="mean RPS (lower is better)", height=330, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.caption("Accuracy improves for both as the match goes on (fewer goals left to happen); the market "
                   "stays ahead because it also sees red cards, injuries, momentum and announced added time.")

# ------------------------------------------------------------------ 6 importance
with tabs[5]:
    st.header("Feature importance")
    imp, sc = load("importance.csv"), load("importance_scores.csv")
    if imp is None:
        st.info("Run build_dashboard_data.py importance.")
    else:
        st.write("A gradient-boosted tree model predicts the result from pre-match features (trained on "
                 "2016/17-2018/19, scored on 2019/20-2022/23). **Permutation importance** = how much worse "
                 "the validation RPS gets when one feature is shuffled.")
        c = st.columns(2)
        for i, fs in enumerate(["without market", "with market"]):
            t = imp[imp["feature set"] == fs].sort_values("rps_increase")
            fig = go.Figure(go.Bar(x=t.rps_increase, y=t.feature, orientation="h", error_x=dict(array=t.sd),
                                   marker_color=np.where(t.feature.str.startswith("market"), COL["market"], COL["model"])))
            fig.update_layout(title=f"Features {fs}", xaxis_title="RPS increase when shuffled", height=460,
                              margin=dict(t=40, l=10))
            c[i].plotly_chart(fig, width="stretch")
        st.dataframe(sc, hide_index=True,
                     column_config={"GBM RPS (validation)": st.column_config.NumberColumn(format="%.5f")})
        st.markdown("""
- **Without the market**, our own Dixon–Coles probabilities are the most useful inputs, followed by the
  xG-rate and recent shots on target: shot data carries information beyond goals.
- **With the market**, its probabilities dominate everything else by an order of magnitude.
- The tree model itself **does worse than both the market and our statistical model** on its own: with a
  few thousand noisy matches, flexible ML overfits. Importance shows what the tree relied on, not that
  those features beat the market.
""")

# ------------------------------------------------------------------ 7 efficiency
with tabs[6]:
    st.header("Is anything left that the market misses?")
    st.dataframe(pd.DataFrame([
        ["Other bookmakers vs Pinnacle (consensus)", "Some books move first, but too little to beat the margin", "No edge"],
        ["Weather vs goals (over/under 2.5)", "No effect beyond the closing price", "Priced in"],
        ["Crowd-free football 2020/21", "Market cut home advantage almost immediately", "Priced in"],
        ["Popular clubs", "Soft books overcharge big-club backers ~1 pt; Pinnacle fair", "Soft books only"],
        ["In-play match odds vs over/under", "Match odds carry extra information; trade not significant yet", "Open lead"],
        ["xG-style ratings", "Improve our model, but market gives them ~0 weight", "Priced in"],
    ], columns=["Test", "Result", "Verdict"]), hide_index=True, width="stretch")
    gm = load("ghost_monthly.csv", parse_dates=["month"])
    if gm is not None:
        st.subheader("Crowd-free football: priced vs actual home advantage")
        gm = gm[gm.n >= 150]
        fig = go.Figure()
        fig.add_vrect(x0="2020-03-15", x1="2021-05-31", fillcolor="lightgrey", opacity=0.3, line_width=0,
                      annotation_text="no crowds", annotation_position="top left")
        fig.add_trace(go.Scatter(x=gm.month, y=gm.actual_home_edge, mode="markers", name="actual P(home) − P(away)",
                                 marker=dict(color=COL["actual"])))
        fig.add_trace(go.Scatter(x=gm.month, y=gm.priced_home_edge, name="market-priced", line=dict(color=COL["market"])))
        fig.update_layout(yaxis_title="home win rate − away win rate", height=360, margin=dict(t=30),
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.caption("18 leagues, monthly. The priced home edge dropped as soon as games restarted without fans.")
    ww = load("weather_wind.csv")
    if ww is not None:
        st.subheader("Wind at kick-off vs over 2.5 goals (English leagues)")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ww.wind_bucket, y=ww["diff"] * 100, error_y=dict(array=1.96 * ww.se * 100),
                             marker_color=COL["market"]))
        fig.add_hline(y=0)
        fig.update_layout(xaxis_title="wind (km/h)", yaxis_title="actual − market P(over 2.5), pts", height=320,
                          margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.caption("Bars straddle zero: whatever wind does to scoring, the closing price already reflects it.")

# ------------------------------------------------------------------ 8 infrastructure
with tabs[7]:
    st.header("How it's built")
    st.graphviz_chart("""
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f4f6f8", fontname="Helvetica"];
  subgraph cluster_d { label="Data"; style=dashed;
    fd [label="football-data.co.uk\\nresults, odds, shots"]; bf [label="Betfair BASIC\\nin-play prices"];
    sb [label="StatsBomb open data\\ngoal times, shot xG"]; om [label="Open-Meteo\\nweather"]; }
  subgraph cluster_m { label="Models (src/sportsq)"; style=dashed;
    imp [label="implied.py\\nmargin removal"]; dc [label="dixon_coles.py / xg.py\\nteam ratings → score grid"];
    ipl [label="inplay.py\\nPoisson process, stoppage time,\\nscore effects"]; bfp [label="betfair.py\\nparse streams,\\nrebuild timelines"]; }
  subgraph cluster_e { label="Evaluation"; style=dashed;
    wf [label="walk-forward\\n(no lookahead)"]; met [label="metrics.py\\nRPS, bootstrap CIs"];
    bl [label="market blend"]; bt [label="backtest, CLV,\\nKelly"]; }
  fd -> imp; fd -> dc; sb -> ipl; sb -> dc [style=dotted, label="xG calibration"]; bf -> bfp -> ipl;
  om -> met [style=dotted]; imp -> bl; dc -> wf -> met; wf -> bl; wf -> bt; ipl -> met;
  met -> dash [label=""]; dash [label="this dashboard", fillcolor="#fde7d3"];
}""")
    st.markdown("""
**Discipline that keeps the results honest**
- **Simulation first:** every method is run on synthetic leagues with known truth; planted effects must be recovered
  and the null world must produce no false edges.
- **Time-ordered splits:** development 2016/17–2018/19 for choices, validation 2019/20–2022/23 for reporting,
  **2023/24+ locked** for one final test.
- **Pre-registration:** pass/fail rules written in the trials log before seeing new data.
- **Paired, block-bootstrapped confidence intervals** on every comparison.
- **57 unit tests:** exact gradients, parameter recovery, no-lookahead checks, Monte Carlo vs analytic pricing.
""")
    st.dataframe(pd.DataFrame([
        ["data.py", "download and standardise football-data CSVs"],
        ["implied.py", "remove bookmaker margin: multiplicative, power, Shin"],
        ["ratings.py", "Elo and pi-ratings, ordered logit to 1X2"],
        ["dixon_coles.py", "Dixon–Coles goals model with time decay"],
        ["xg.py", "ratings on a goals/xG mix; cross-source team-name matching"],
        ["inplay.py", "in-play pricing: analytic, Monte Carlo, time-varying rates, score effects"],
        ["betfair.py", "Betfair historical stream parser and match timelines"],
        ["backtest.py / staking.py", "walk-forward refits, market blend, value bets, Kelly, CLV"],
        ["metrics.py", "RPS, log loss, Brier, calibration, paired block bootstrap"],
        ["simulate.py", "synthetic leagues and markets with injectable inefficiencies"],
    ], columns=["module", "role"]), hide_index=True, width="stretch")

st.divider()
st.caption("Data: football-data.co.uk (results, shots, bookmaker odds); Betfair Exchange historical data "
           "(in-play, aggregates only in the public version); StatsBomb open data (goal times, xG calibration); "
           "Open-Meteo (weather, CC BY 4.0). Seasons 2016/17–2022/23; the 2023/24+ holdout is not used. "
           "Research project, not betting advice.")
