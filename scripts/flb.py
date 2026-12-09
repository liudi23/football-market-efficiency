"""Favourite-longshot bias on Pinnacle vs soft-book closing prices.

Pre-registered in logs/trials_log.md (2026-12-09). Six leagues D1, E0, E1, F1,
I1, SP1; matches before 2023-07-01 only (holdout untouched). Development
seasons 2012/13-2018/19 are only used for a pipeline check on a planted edge;
all hypothesis numbers are on the validation seasons 2019/20-2022/23.

Usage:
    PYTHONPATH=src python3 scripts/flb.py                 # all six leagues
    PYTHONPATH=src python3 scripts/flb.py --league E0     # one league (debug)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sportsq import metrics
from sportsq.implied import METHODS

ROOT = Path(__file__).resolve().parents[1]
LEAGUES = ["D1", "E0", "E1", "F1", "I1", "SP1"]
LOCKED_SEASONS = {"2324", "2425", "2526", "2627"}

# splits (kept together with the project)
VAL_END = pd.Timestamp("2023-07-01")
VAL_START = pd.Timestamp("2019-07-01")
DEV_END = VAL_START

# frozen in the pre-reg
BAND_EDGES = np.array([0.0, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 1.0])
BAND_LABELS = [f"[{BAND_EDGES[i]:.2f}, {BAND_EDGES[i + 1]:.2f})"
               for i in range(len(BAND_EDGES) - 1)]
N_BOOT_CI = 2000
N_BOOT_SLOPE = 1000
SEED = 0

MARGINS = ["multiplicative", "power", "shin"]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_raw(leagues) -> pd.DataFrame:
    """Load every pre-holdout CSV for `leagues`, returning raw columns + helpers."""
    frames = []
    for lg in leagues:
        for f in sorted((ROOT / "data/raw").glob(f"{lg}_*.csv")):
            m = re.match(r"([A-Z0-9]+)_(\d{4})\.csv", f.name)
            if not m:
                continue
            s = m.group(2)
            if s in LOCKED_SEASONS:
                continue
            d = pd.read_csv(f, encoding="latin1", on_bad_lines="skip")
            d.columns = [c.replace("﻿", "").replace("﻿", "") for c in d.columns]
            d["league"], d["season"] = lg, s
            d["date"] = pd.to_datetime(d.Date, format="mixed", dayfirst=True, errors="coerce")
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["date", "FTR"])
    df = df[df.date < VAL_END].reset_index(drop=True)
    df["week"] = df.date.dt.to_period("W").astype(str)
    df["y"] = df.FTR.map({"H": 0, "D": 1, "A": 2}).astype(int)
    return df


def pool_hda(df: pd.DataFrame, cols, method: str) -> pd.DataFrame:
    """Flatten (match, outcome) -> one row per outcome with implied p, win, odds, week.

    Returns only rows where the three odds exist and are > 1.
    """
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return pd.DataFrame(columns=["implied", "odds", "win", "week", "match_id", "date", "league", "season"])
    odds = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    ok = np.isfinite(odds).all(1) & (odds > 1).all(1)
    p = np.full_like(odds, np.nan)
    p[ok] = METHODS[method](odds[ok])
    rows = []
    for j in range(3):
        rows.append(pd.DataFrame({
            "implied": p[:, j],
            "odds": odds[:, j],
            "win": (df.y.to_numpy() == j).astype(int),
            "week": df.week.to_numpy(),
            "date": df.date.to_numpy(),
            "league": df.league.to_numpy(),
            "season": df.season.to_numpy(),
            "match_id": df.index.to_numpy(),
        }))
    out = pd.concat(rows, ignore_index=True).dropna(subset=["implied"])
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def reliability(x: pd.DataFrame, n_boot=N_BOOT_CI, seed=SEED) -> pd.DataFrame:
    """Per-band mean implied vs observed, with a block-bootstrap-by-week CI on the residual."""
    bands = pd.cut(x.implied, BAND_EDGES, labels=BAND_LABELS,
                   include_lowest=True, right=False)
    rows = []
    for lbl in BAND_LABELS:
        sel = (bands == lbl).to_numpy()
        if sel.sum() < 30:
            continue
        s = x.loc[sel]
        d = (s.win - s.implied).to_numpy()
        res = metrics.paired_bootstrap(d, np.zeros_like(d),
                                       groups=s.week.to_numpy(),
                                       n_boot=n_boot, seed=seed)
        rows.append({
            "band": lbl,
            "n": int(sel.sum()),
            "implied": float(s.implied.mean()),
            "observed": float(s.win.mean()),
            "residual": res["mean_diff"],
            "ci_low": res["ci_low"],
            "ci_high": res["ci_high"],
        })
    return pd.DataFrame(rows)


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _fit_slope(p, y):
    """MLE for P(Y=1) = sigmoid(a + b * logit(p)). Returns (a, b)."""
    lx = _logit(p)

    def nll(th):
        a, b = th
        z = a + b * lx
        return -np.sum(y * z - np.logaddexp(0.0, z))

    res = minimize(nll, [0.0, 1.0], method="BFGS")
    return float(res.x[0]), float(res.x[1])


def slope_with_ci(x: pd.DataFrame, n_boot=N_BOOT_SLOPE, seed=SEED) -> dict:
    p = x.implied.to_numpy()
    y = x.win.to_numpy()
    w = x.week.to_numpy()
    a, b = _fit_slope(p, y)

    rng = np.random.default_rng(seed)
    weeks = pd.unique(w)
    idx_by_week = {wk: np.flatnonzero(w == wk) for wk in weeks}
    b_boot = []
    for _ in range(n_boot):
        sample = rng.choice(weeks, size=len(weeks), replace=True)
        idx = np.concatenate([idx_by_week[wk] for wk in sample])
        try:
            _, bb = _fit_slope(p[idx], y[idx])
            b_boot.append(bb)
        except Exception:
            pass
    lo, hi = np.percentile(b_boot, [2.5, 97.5]) if b_boot else (np.nan, np.nan)
    return {"a": a, "b": b, "b_lo": float(lo), "b_hi": float(hi),
            "b_boot": np.array(b_boot)}


def paired_slope_diff(x_a: pd.DataFrame, x_b: pd.DataFrame, n_boot=N_BOOT_SLOPE,
                      seed=SEED) -> dict:
    """Common-match paired difference (slope_a - slope_b), resampling weeks.

    Matches are aligned by match_id so the bootstrap is paired: each resampled
    week contributes the same rows to both estimates.
    """
    common = sorted(set(x_a.match_id) & set(x_b.match_id))
    a = x_a[x_a.match_id.isin(common)].sort_values(["match_id", "win"]).reset_index(drop=True)
    b = x_b[x_b.match_id.isin(common)].sort_values(["match_id", "win"]).reset_index(drop=True)
    assert len(a) == len(b), "common rows differ after alignment"
    diff = _fit_slope(a.implied.to_numpy(), a.win.to_numpy())[1] - \
        _fit_slope(b.implied.to_numpy(), b.win.to_numpy())[1]

    w = a.week.to_numpy()
    rng = np.random.default_rng(seed)
    weeks = pd.unique(w)
    idx_by_week = {wk: np.flatnonzero(w == wk) for wk in weeks}
    boot = []
    for _ in range(n_boot):
        sample = rng.choice(weeks, size=len(weeks), replace=True)
        idx = np.concatenate([idx_by_week[wk] for wk in sample])
        try:
            da = _fit_slope(a.implied.to_numpy()[idx], a.win.to_numpy()[idx])[1]
            db = _fit_slope(b.implied.to_numpy()[idx], b.win.to_numpy()[idx])[1]
            boot.append(da - db)
        except Exception:
            pass
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    return {"diff": float(diff), "lo": float(lo), "hi": float(hi), "n_common": len(a)}


def roi_by_band(x: pd.DataFrame, n_boot=N_BOOT_CI, seed=SEED) -> pd.DataFrame:
    bands = pd.cut(x.implied, BAND_EDGES, labels=BAND_LABELS,
                   include_lowest=True, right=False)
    rows = []
    for lbl in BAND_LABELS:
        sel = (bands == lbl).to_numpy()
        if sel.sum() < 30:
            continue
        s = x.loc[sel]
        r = (s.odds.to_numpy() * s.win.to_numpy() - 1.0)
        res = metrics.paired_bootstrap(r, np.zeros_like(r),
                                       groups=s.week.to_numpy(),
                                       n_boot=n_boot, seed=seed)
        rows.append({
            "band": lbl,
            "n": int(sel.sum()),
            "mean_odds": float(s.odds.mean()),
            "roi": res["mean_diff"],
            "ci_low": res["ci_low"],
            "ci_high": res["ci_high"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def plot_calibration(series, out_path: Path):
    """series: list of (label, reliability_df). Reliability plot with CIs."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1,
            label="perfect calibration")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for (lbl, r), c in zip(series, colors):
        x = r.implied.to_numpy()
        y = r.observed.to_numpy()
        yerr = np.vstack([y - (r.implied + r.ci_low), (r.implied + r.ci_high) - y])
        ax.errorbar(x, y, yerr=yerr, fmt="o-", color=c, capsize=3, label=lbl)
    ax.set_xlabel("implied probability (band mean)")
    ax.set_ylabel("observed win rate")
    ax.set_title("Reliability by implied-probability band (H/D/A pooled)\n"
                 "validation seasons 2019/20-2022/23, 6 leagues")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in ("implied", "observed"):
        if c in out:
            out[c] = out[c].map(lambda v: f"{v:.3f}")
    for c in ("residual", "ci_low", "ci_high"):
        if c in out:
            out[c] = out[c].map(lambda v: f"{v:+.4f}")
    for c in ("mean_odds",):
        if c in out:
            out[c] = out[c].map(lambda v: f"{v:.2f}")
    for c in ("roi",):
        if c in out:
            out[c] = out[c].map(lambda v: f"{v:+.4f}")
    return out.to_markdown(index=False)


def fmt_slope(s: dict) -> str:
    return f"slope b = {s['b']:.3f} (95% CI {s['b_lo']:.3f} to {s['b_hi']:.3f}); intercept a = {s['a']:+.3f}"


def main(leagues):
    print(f"loading {leagues}...")
    df = load_raw(leagues)
    print(f"  {len(df)} matches (date < {VAL_END.date()})")
    val = df[df.date >= VAL_START].reset_index(drop=True)
    print(f"  validation subset: {len(val)}; dev subset: {(df.date < DEV_END).sum()}")

    # Pinnacle close (all three margins), Pinnacle open, soft-book close (Avg close + B365 close),
    # soft-book open (Avg/BbAv averaged into .avg_h-like via raw Avg or BbAv), B365 open.
    PSC = ["PSCH", "PSCD", "PSCA"]
    PS = ["PSH", "PSD", "PSA"]
    AVGC = ["AvgCH", "AvgCD", "AvgCA"]
    B365C = ["B365CH", "B365CD", "B365CA"]

    pools = {}
    for mg in MARGINS:
        pools[("PSC", mg)] = pool_hda(val, PSC, mg)
    pools[("PS", "multiplicative")] = pool_hda(val, PS, "multiplicative")
    pools[("AVGC", "multiplicative")] = pool_hda(val, AVGC, "multiplicative")
    pools[("AVGC", "shin")] = pool_hda(val, AVGC, "shin")
    pools[("B365C", "multiplicative")] = pool_hda(val, B365C, "multiplicative")

    # ------- Hypothesis-level computations
    print("computing reliability, slopes, ROI...")
    rel = {k: reliability(v) for k, v in pools.items()}
    slopes = {k: slope_with_ci(v) for k, v in pools.items()}
    roi_pinnacle = {mg: roi_by_band(pools[("PSC", mg)]) for mg in MARGINS}

    # H3: paired slope difference AVGC vs PSC (multiplicative), common 2019/20-2022/23
    diff_avg = paired_slope_diff(pools[("AVGC", "multiplicative")],
                                 pools[("PSC", "multiplicative")])
    diff_b365 = paired_slope_diff(pools[("B365C", "multiplicative")],
                                  pools[("PSC", "multiplicative")])

    # ------- figure
    fig_path = ROOT / "reports/flb_calibration.png"
    plot_calibration([
        ("Pinnacle close, multiplicative", rel[("PSC", "multiplicative")]),
        ("Pinnacle close, Shin",           rel[("PSC", "shin")]),
        ("Soft-book avg close, mult.",     rel[("AVGC", "multiplicative")]),
    ], fig_path)
    print(f"  wrote {fig_path}")

    # ------- report
    lines = []
    lines += [
        "# Favourite-longshot bias (FLB)", "",
        f"Pre-registered 2026-12-09 (`logs/trials_log.md`). "
        f"Six leagues D1, E0, E1, F1, I1, SP1; date < {VAL_END.date()} (holdout untouched). "
        f"Reported numbers are on validation seasons 2019/20-2022/23; development seasons are not shown.",
        "",
        f"Matches: dev {(df.date < DEV_END).sum()}, validation {len(val)}.",
        "Pooled over H/D/A outcomes; one row per (match, outcome). All CIs are "
        f"paired block bootstraps by iso-week via `metrics.paired_bootstrap` (n_boot={N_BOOT_CI} "
        f"for residuals/ROI, {N_BOOT_SLOPE} for slopes).",
        "",
        "## 1. H1: Pinnacle close, multiplicative margin — do longshots over-price?",
        "",
        md_table(rel[("PSC", "multiplicative")]),
        "",
        "Residual = observed - implied; negative in a low-probability band means the market "
        "over-states longshot win rates (classic FLB).",
        "",
        f"- {fmt_slope(slopes[('PSC', 'multiplicative')])}",
        "",
        "## 2. H2: do power and Shin remove it?",
        "",
    ]
    for mg in ("power", "shin"):
        lines += [f"### Pinnacle close, {mg}", "",
                  md_table(rel[("PSC", mg)]), "",
                  f"- {fmt_slope(slopes[('PSC', mg)])}", ""]

    lines += [
        "## 3. H3: soft books vs Pinnacle (common support, 2019/20-2022/23)",
        "",
        "### Soft-book average close (AvgC*), multiplicative",
        "",
        md_table(rel[("AVGC", "multiplicative")]),
        "",
        f"- {fmt_slope(slopes[('AVGC', 'multiplicative')])}",
        "",
        "### Bet365 close (B365C*), multiplicative",
        "",
        md_table(rel[("B365C", "multiplicative")]),
        "",
        f"- {fmt_slope(slopes[('B365C', 'multiplicative')])}",
        "",
        "### Paired slope difference (soft - Pinnacle, same matches)",
        "",
        f"- Avg close minus Pinnacle close (mult.): "
        f"{diff_avg['diff']:+.3f} (95% CI {diff_avg['lo']:+.3f} to {diff_avg['hi']:+.3f}), "
        f"n_common={diff_avg['n_common']}.",
        f"- B365 close minus Pinnacle close (mult.): "
        f"{diff_b365['diff']:+.3f} (95% CI {diff_b365['lo']:+.3f} to {diff_b365['hi']:+.3f}), "
        f"n_common={diff_b365['n_common']}.",
        "",
        "Negative = soft book's slope is further below 1 than Pinnacle's, i.e. stronger FLB.",
        "",
        "## 4. H4: flat-stake ROI by band at Pinnacle close",
        "",
    ]
    for mg in MARGINS:
        lines += [f"### Pinnacle close, {mg} margin", "",
                  md_table(roi_pinnacle[mg]), ""]

    # ------- verdict (5-line)
    # Classic FLB in logistic(outcome) ~ a + b*logit(implied): b > 1 means longshots
    # over-priced (observed < implied at low p). Pre-reg originally stated the direction
    # backward; corrected in the trials-log entry before this run.
    b_mult = slopes[("PSC", "multiplicative")]
    b_shin = slopes[("PSC", "shin")]
    b_pow = slopes[("PSC", "power")]
    h1 = ("SUPPORTED" if b_mult["b_lo"] > 1
          else "not supported (reverse-FLB)" if b_mult["b_hi"] < 1
          else "tie (CI straddles 1)")
    h2_shin = "yes" if b_shin["b_lo"] <= 1 <= b_shin["b_hi"] else "no"
    h2_pow = "yes" if b_pow["b_lo"] <= 1 <= b_pow["b_hi"] else "no"
    h3_avg = "SUPPORTED" if diff_avg["lo"] > 0 else "not supported"
    h3_b365 = "SUPPORTED" if diff_b365["lo"] > 0 else "not supported"
    any_pos = any((roi_pinnacle[mg].ci_low > 0).any() for mg in MARGINS)
    h4 = "SUPPORTED (no band has CI above 0)" if not any_pos else "NOT supported (at least one band has CI > 0)"

    lines += [
        "## 5. Verdict",
        "",
        f"- H1 (Pinnacle close, multiplicative: slope > 1): **{h1}** "
        f"(b = {b_mult['b']:.3f}, CI {b_mult['b_lo']:.3f}-{b_mult['b_hi']:.3f}).",
        f"- H2 (Shin / power leave slope CI straddling 1): Shin? {h2_shin} "
        f"(b = {b_shin['b']:.3f}, CI {b_shin['b_lo']:.3f}-{b_shin['b_hi']:.3f}); "
        f"power? {h2_pow} (b = {b_pow['b']:.3f}, CI {b_pow['b_lo']:.3f}-{b_pow['b_hi']:.3f}).",
        f"- H3 (soft slope > Pinnacle slope, i.e. stronger FLB): Avg close **{h3_avg}** "
        f"(diff {diff_avg['diff']:+.3f}, CI {diff_avg['lo']:+.3f} to {diff_avg['hi']:+.3f}); "
        f"B365 **{h3_b365}** (diff {diff_b365['diff']:+.3f}, CI {diff_b365['lo']:+.3f} to {diff_b365['hi']:+.3f}).",
        f"- H4 (no Pinnacle-close band has positive flat-stake ROI): **{h4}**.",
        "- Several hypotheses were tested; single-band p-values should be read with that in mind. "
        "Confidence intervals are percentile block bootstraps by week, not frequentist p-values. "
        "Direction of H1-H3 was corrected in `logs/trials_log.md` on 2026-12-09 (slope sign).",
        "",
        f"Figure: `reports/flb_calibration.png`.",
    ]

    out = ROOT / "reports/flb.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    print()
    print("\n".join(lines[-14:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", default=None, help="run on one league only (debug)")
    args = ap.parse_args()
    main([args.league] if args.league else LEAGUES)
