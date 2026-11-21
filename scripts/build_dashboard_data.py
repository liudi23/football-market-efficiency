"""Precompute everything the Streamlit dashboard shows, so the app only reads
small CSVs (no model fitting while you click).  Seasons up to 2022/23 only:
the 2023/24+ holdout is never read.

  PYTHONPATH=src python3 scripts/build_dashboard_data.py all
  (or one step: prematch | importance | inplay | efficiency | public)

Inputs: data/processed/xg_wf_shots_*.csv (from scripts/xg_eval.py), Betfair
in-play prices (scripts/betfair_epl.py), football-data CSVs, weather files.
Output: data/dashboard/*.csv (full, local only, gitignored)

`public` copies the files that are safe to publish into dashboard/data/ (committed,
used by the hosted app). Betfair's raw in-play prices are NOT copied: Betfair
historical data is licensed for personal use, so only accuracy aggregated over
all matches is published.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from sportsq import metrics                      # noqa: E402
from sportsq.implied import implied              # noqa: E402

OUT = ROOT / "data/dashboard"
LEAGUES = ["E0", "SP1", "D1", "I1", "F1"]
DEV_END, VAL_END = "2019-07-01", "2023-07-01"


def prematch():
    w = pd.concat([pd.read_csv(ROOT / f"data/processed/xg_wf_shots_{l}.csv") for l in LEAGUES])
    w = w.dropna(subset=["close_h", "close_d", "close_a"]).copy()
    w["date"] = pd.to_datetime(w.date)
    w = w[w.date < VAL_END]
    mk = implied(w[["close_h", "close_d", "close_a"]].to_numpy(float), "shin")
    o = pd.DataFrame({
        "date": w.date.dt.date, "season": w.season, "league": w.league, "home": w.home, "away": w.away,
        "hg": w.hg, "ag": w.ag, "result": w.result,
        "split": np.where(w.date < DEV_END, "development", "validation"),
        "mkt_h": mk[:, 0], "mkt_d": mk[:, 1], "mkt_a": mk[:, 2],
        "model_h": w["a0.5_h"], "model_d": w["a0.5_d"], "model_a": w["a0.5_a"],
        "dc_h": w.dc_h, "dc_d": w.dc_d, "dc_a": w.dc_a,
        "model_over": w["a0.5_over"], "dc_over": w.dc_over,
        "model_lh": w["a0.5_lh"], "model_la": w["a0.5_la"],
        "open_h": w.open_h, "open_d": w.open_d, "open_a": w.open_a,
        "close_h": w.close_h, "close_d": w.close_d, "close_a": w.close_a,
        "ou_open_over": w.ou_over, "ou_open_under": w.ou_under,
        "ou_close_over": w.ou_close_over, "ou_close_under": w.ou_close_under,
        "hst": w.hst, "ast": w.ast, "hxg_proxy": w.hxg, "axg_proxy": w.axg})
    oo, ou = o.ou_close_over.to_numpy(float), o.ou_close_under.to_numpy(float)
    o["mkt_over"] = (1 / oo) / (1 / oo + 1 / ou)
    o.to_csv(OUT / "prematch.csv", index=False)
    print(f"prematch: {len(o)} matches")


def _form(fd, n=5):
    """Each side's average over its previous n league matches (no lookahead)."""
    fd = fd.sort_values("date").reset_index(drop=True)
    fd["mid"] = fd.index
    h = pd.DataFrame({"mid": fd.mid, "date": fd.date, "team": fd.home, "gf": fd.hg, "ga": fd.ag,
                      "sf": fd.hst, "sa": fd.ast, "side": "h"})
    a = pd.DataFrame({"mid": fd.mid, "date": fd.date, "team": fd.away, "gf": fd.ag, "ga": fd.hg,
                      "sf": fd.ast, "sa": fd.hst, "side": "a"})
    lg = pd.concat([h, a]).sort_values(["date", "mid"])
    g = lg.groupby("team")
    for c in ["gf", "ga", "sf", "sa"]:
        lg[f"{c}5"] = g[c].transform(lambda s: s.shift(1).rolling(n, min_periods=3).mean())
    lg["rest"] = g.date.diff().dt.days.clip(upper=21)
    wide = lg.pivot(index="mid", columns="side", values=["gf5", "ga5", "sf5", "sa5", "rest"])
    wide.columns = [f"{s}_{c}" for c, s in wide.columns]
    return fd.join(wide, on="mid")


def importance():
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = pd.read_csv(OUT / "prematch.csv", parse_dates=["date"])
    p = _form(p)
    y = metrics.encode(p.result)
    feats_model = {
        "model P(home)": p.model_h, "model P(away)": p.model_a,
        "model home xG rate": p.model_lh, "model away xG rate": p.model_la,
        "goals-only P(home)": p.dc_h,
        "home goals scored, last 5": p.h_gf5, "home goals conceded, last 5": p.h_ga5,
        "away goals scored, last 5": p.a_gf5, "away goals conceded, last 5": p.a_ga5,
        "home shots on target, last 5": p.h_sf5, "away shots on target, last 5": p.a_sf5,
        "home days since last match": p.h_rest, "away days since last match": p.a_rest}
    feats_mkt = {"market P(home)": p.mkt_h, "market P(away)": p.mkt_a, **feats_model}
    dev = (p.split == "development").to_numpy()
    val = ~dev
    rows, scores = [], []
    rng = np.random.default_rng(0)
    for name, F in (("without market", feats_model), ("with market", feats_mkt)):
        X = pd.DataFrame(F)
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                             l2_regularization=1.0, random_state=0)
        clf.fit(X[dev], y[dev])
        P = clf.predict_proba(X[val])
        base = metrics.rps(P, y[val]).mean()
        scores.append({"feature set": name, "GBM RPS (validation)": base})
        for f in X.columns:
            inc = []
            for _ in range(5):
                Xp = X[val].copy()
                Xp[f] = rng.permutation(Xp[f].to_numpy())
                inc.append(metrics.rps(clf.predict_proba(Xp), y[val]).mean() - base)
            rows.append({"feature set": name, "feature": f, "rps_increase": np.mean(inc),
                         "sd": np.std(inc)})
    scores.append({"feature set": "market alone", "GBM RPS (validation)": metrics.rps(
        p.loc[val, ["mkt_h", "mkt_d", "mkt_a"]].to_numpy(), y[val]).mean()})
    scores.append({"feature set": "best model alone", "GBM RPS (validation)": metrics.rps(
        p.loc[val, ["model_h", "model_d", "model_a"]].to_numpy(), y[val]).mean()})
    pd.DataFrame(rows).to_csv(OUT / "importance.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "importance_scores.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))


def inplay():
    from sportsq import inplay as ip
    prof = ip.GoalIntensity.from_dict(json.loads((ROOT / "data/processed/goal_intensity.json").read_text()))
    d = pd.read_csv(ROOT / "data/processed/betfair_epl_2223_inplay.csv")
    out, t0 = [], time.time()
    for (date, home, away), g in d.groupby(["date", "home", "away"], sort=False):
        k = g.iloc[0]
        ph, pa, po = k.mkt_h, k.mkt_a, k.mkt_over25
        lam1, _ = ip.fit_prematch_rates(ph, pa, po)

        def tv_fn(lh, la):
            r = ip.price_tv(prof, lh, la, 0, 0, 0.0, 1)
            return r["1x2"][0][0], r["1x2"][0][2], r["over"][0][2]
        lam3, _ = ip.fit_rates(tv_fn, ph, pa, po, x0=lam1)
        m3 = ip.price_tv(prof, *lam3, g.hg.to_numpy(), g.ag.to_numpy(),
                         g.minute.to_numpy(float), g.period.to_numpy())
        k25 = list(np.round(m3["lines"], 1)).index(2.5)
        e = g[["date", "home", "away", "minute", "period", "hg", "ag", "since_goal",
               "mkt_h", "mkt_d", "mkt_a", "mkt_over25", "FTHG", "FTAG"]].copy()
        e["m3_h"], e["m3_d"], e["m3_a"] = m3["1x2"].T
        e["m3_over25"] = m3["over"][:, k25]
        e.loc[e.hg + e.ag >= 3, ["m3_over25", "mkt_over25"]] = 1.0
        out.append(e)
    pd.concat(out).to_csv(OUT / "inplay_paths.csv", index=False)
    print(f"inplay: {len(out)} matches in {time.time() - t0:.0f}s")


def efficiency():
    import ghost_games as gg
    g = gg.load()
    g["month"] = g.date.dt.to_period("M").dt.to_timestamp()
    m = g.groupby("month").agg(n=("rH", "size"), residual=("rH", "mean"), sd=("rH", "std"),
                               priced_edge=("pH", "mean"), home_win=("H", "mean")).reset_index()
    m["priced_home_edge"] = g.assign(e=g.pH - g.pA).groupby("month").e.mean().values
    m["actual_home_edge"] = g.assign(e=g.H - g.A).groupby("month").e.mean().values
    m["se"] = m.sd / np.sqrt(m.n)
    m.to_csv(OUT / "ghost_monthly.csv", index=False)
    try:
        import weather_ou as wo
        w = wo.attach_weather(wo.load_matches()).dropna(subset=["wind_ko"])
        w["wind_bucket"] = pd.cut(w.wind_ko, [0, 15, 25, 35, 100],
                                  labels=["<15", "15-25", "25-35", "35+"], right=False)
        b = w.groupby("wind_bucket", observed=True).agg(n=("over", "size"), over=("over", "mean"),
                                                        market=("p_mkt", "mean")).reset_index()
        b["diff"] = b.over - b.market
        b["se"] = np.sqrt(b.over * (1 - b.over) / b.n)
        b.to_csv(OUT / "weather_wind.csv", index=False)
    except Exception as e:                                 # weather files are optional
        print("weather skipped:", e)
    print("efficiency: done")


INPLAY_BINS = [-1, 0, 15, 30, 45, 60, 75, 85, 200]
INPLAY_LABELS = ["kick-off", "1-15", "16-30", "31-45+", "46-60", "61-75", "76-85", "86-90+"]


def inplay_accuracy(ip):
    """Mean RPS of market and model by match-minute bin, over all matches.

    Snapshots within 3 minutes after a goal are dropped (as in the Step 6
    evaluation): the market is suspended then and its last traded price is
    still the pre-goal price, which would flatter the model."""
    ip = ip[~(ip.since_goal < 3)]
    x = np.where(ip.period == 1, ip.minute.clip(upper=45), 45 + (ip.minute - 45).clip(lower=0, upper=50))
    b = pd.cut(x, INPLAY_BINS, labels=INPLAY_LABELS)
    y = np.select([ip.FTHG > ip.FTAG, ip.FTHG == ip.FTAG], [0, 1], 2)
    r = lambda c: metrics.rps(ip[c].to_numpy(), y)
    t = pd.DataFrame({"bin": b, "rps_mkt": r(["mkt_h", "mkt_d", "mkt_a"]),
                      "rps_m3": r(["m3_h", "m3_d", "m3_a"]), "match": ip.date + ip.home})
    g = t.groupby("bin", observed=True).agg(rps_mkt=("rps_mkt", "mean"), rps_m3=("rps_m3", "mean"),
                                            snapshots=("rps_mkt", "size"), matches=("match", "nunique"))
    return g.reset_index()


def public():
    import shutil
    dst = ROOT / "dashboard/data"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ["prematch.csv", "importance.csv", "importance_scores.csv", "ghost_monthly.csv", "weather_wind.csv"]:
        if (OUT / f).exists():
            shutil.copy(OUT / f, dst / f)
    ip = pd.read_csv(OUT / "inplay_paths.csv")
    inplay_accuracy(ip).to_csv(dst / "inplay_accuracy.csv", index=False)
    assert not (dst / "inplay_paths.csv").exists(), "raw Betfair prices must not be published"
    print("public files:", sorted(p.name for p in dst.iterdir()))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"prematch": prematch, "importance": importance, "inplay": inplay, "efficiency": efficiency,
             "public": public}
    for s in (steps if sys.argv[1] == "all" else [sys.argv[1]]):
        steps[s]()
