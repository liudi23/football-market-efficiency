# Task A — audit evidence (Claude, 9 Dec 2026)

Builder prepared this for the independent reviewer (`AGENTS.md`). Each item lists
the files and specific lines that implement the control, says what the code
does, and gives a builder verdict: **OK / suspect / bug**. Nothing has been
fixed; fixes wait on `review/R1.md`.

Tests state at the start of the audit: `logs/run_tests.sh` → **57 passed in
29.27s** on `main @ 4966ad5`.

Working tree clean apart from untracked `AGENTS.md`, `CLAUDE.md`, `docs/HANDOFF_2026-12-09.md`.

---

## Item 1 — holdout lock (2023-07-01 onwards is never fit or evaluated)

`data/raw/` has CSVs for every football-data season up to **2627**; `data/processed/`
has `betfair_epl_2425_{inplay,markets,matches}.csv` (Betfair holdout files).
These must only be read by the single planned final test (not today).

I grepped every script and every `src/sportsq/*.py` for date filters, season
filters, and reads of holdout files. Three kinds of guard are in use:

1. **Date filter `df.date < "2023-07-01"`** — the primary defence.
2. **Explicit `LOCKED` season set** — belt-and-braces where files are loaded by season code.
3. **Hard-coded season list for the analysis window** — "2122" or "2223" as the last entry.

### Summary table

| Script / module | Guard | File:line | Verdict |
|---|---|---|---|
| `scripts/baseline_real.py` | `VAL_END = "2023-07-01"`; `df = df[df.date < val_end]`; `wf = wf[wf.date < val_end]` | `:31`, `:49`, `:82` | OK |
| `scripts/xg_eval.py` | `VAL_END = "2023-07-01"`; `fd = fd[(fd.date >= "2014-07-01") & (fd.date < VAL_END)]` | `:27`, `:54` | OK |
| `scripts/build_dashboard_data.py` | `VAL_END = "2023-07-01"`; `w = w[w.date < VAL_END]` | `:28`, `:35` | OK |
| `scripts/consensus_sharp.py` | `LOCKED = ("2324","2425","2526","2627")`, `if s in LOCKED … continue` | `:8`, `:18` | OK |
| `scripts/consensus_leaders.py` | `TRAIN=("1920","2021"); TEST=("2122","2223")`; `if s not in TRAIN+TEST: continue` | `:8`, `:17–22` | OK |
| `scripts/popular_teams.py` | `SEASONS = ["1617"…"2223"]` hard-coded loop | `:9`, `:27–29` | OK |
| `scripts/ghost_games.py` | `SEASONS = ["1617"…"2223"]`; `if s not in SEASONS: continue` | `:11`, `:17–19` | OK |
| `scripts/weather_ou.py` | `assert not m.season.isin(["2324","2425","2526","2627"]).any()` | `:134` | OK |
| `scripts/inplay_consistency.py` | `assert SEASON not in ("2324","2425","2526","2627"), "locked holdout"` | `:26` | OK |
| `scripts/inplay_eval.py` | `LOCKED_SEASONS = {"2324","2425","2526"}`; `if season in LOCKED_SEASONS: raise SystemExit(...)` | `:41`, `:246–248` | **suspect — 2627 missing from set** |
| `scripts/sim_study.py` | Operates on `simulate()` output only (no real data) | `:46` | OK |
| `scripts/fetch_understat.py` | Docstring: "2023/24+ holdout is deliberately not fetched" | `:2` | OK (external site; not run today) |
| `scripts/download_statsbomb.py` | 2015/16 only (`FULL_LEAGUES_2015`) | `:38` | OK |
| `scripts/betfair_epl.py` | **Downloader/indexer, not an evaluator.** Default `--season 2425` just builds the holdout file (already in `data/processed/`); refused by `inplay_eval.py`. | `:60`, `:143` | OK (file creation only) |
| `src/sportsq/data.py` `load()` | Globs **all** CSVs in `raw_dir`, including holdout seasons; no built-in date filter | `:108` | OK — passive loader, every caller I found filters after it (see table above) |

### Suspected gaps

- **`scripts/inplay_eval.py:41`** — `LOCKED_SEASONS = {"2324", "2425", "2526"}` is
  missing `"2627"`. Not an active leak today (no Betfair 2627 data exists and
  `data/processed/` has no 2627 Betfair file), but it would fail-open if one
  were created. Everywhere else the holdout set is `{2324, 2425, 2526, 2627}`.
  **Recommend:** add `"2627"`.
- **`src/sportsq/data.py:108`** — `load()` globs all raw CSVs, so holdout CSVs
  **do** enter memory and then every caller must remember to filter. Every
  caller I see does, but this is a design risk worth noting; a defensive
  `max_date` argument would make the guard explicit.
- **Processed Betfair holdout files on disk** — `data/processed/betfair_epl_2425_*.csv`
  exist and can be `read_csv`'d by any script. Only `inplay_eval.py` currently
  reads them, and it refuses. I grepped `scripts/ src/` for the string
  `betfair_epl_2425` (and 2324/2526/2627) — no other references.

**Verdict: OK with one minor fix (add 2627 to `LOCKED_SEASONS`).** No path today
fits or evaluates on holdout dates.

---

## Item 2 — walk-forward, no lookahead

### Dixon-Coles walk-forward
- `src/sportsq/backtest.py:17–39` `walk_forward_dc`:
  - `test = d[(d.date >= t) & (d.date < t_next)]` (`:29`)
  - `train = d[(d.date < t) & (d.date >= t - pd.Timedelta(days=window_days))]` (`:31`)
  - `model.fit(train, ref_date=t)` — ref date is the **block start**, so decay
    weights never see future data.
- `src/sportsq/xg.py:78–110` `walk_forward_xg`: identical pattern,
  `tr = d[(d.date < t) & …]`, `t_next = t + refit_days`, re-fits per block.
  The **ρ is taken from the goals fit** at that date (line `:94`), consistent
  with the documented design.

### Elo and pi-ratings
- `src/sportsq/ratings.py:22–41` `Elo.features`: single chronological pass. For
  each row the feature `diff` is computed first (`:33–34`) **and only then** is
  the rating updated with that match's result (`:38–40`). So the pre-match
  feature uses only pre-match information. ✓
- `src/sportsq/ratings.py:53–67` `PiRatings.features`: same structure — `pred`
  is computed at `:58` from the current `home_r`/`away_r`, then the ratings
  updated with the realised score at `:60–66`. ✓
- Between-season regression in `Elo` (`:27–32`) runs on season change, before
  the first match of the new season is scored. Not a lookahead.

**Caveat:** both rating features are computed in one pass over the whole frame,
so they are "oracular" only in the sense of sharing one rolling buffer — but
the per-row ordering is strictly causal.

### MarketBlend
- `src/sportsq/backtest.py:42–55` fits weights with `minimize` on `(p_market,
  p_model, y)` passed in. `xg_eval.py:134–136` fits those weights on the
  **development** slice (`b = MarketBlend().fit(mk[dev], models[k][dev], y[dev])`)
  and then evaluates on validation. ✓

**Verdict: OK.** No lookahead at the per-row level; splits are train-before-test.

---

## Item 3 — xG proxy, α and shot coefficients fitted on development only

- `scripts/xg_eval.py:27` — `START, DEV_END, VAL_END = "2016-07-01", "2019-07-01", "2023-07-01"`.
- **α choice is development-only** — `:99` `dev = (wf.date < DEV_END)`;
  `:104` `dev_rps = {k: metrics.rps(p[dev], y[dev]).mean() ...}`;
  `:105` `best = min(... dev_rps.get)`. Validation RPS is reported separately
  (`:110–117`). ✓
- **Proxy 1 (the "0.31 × SoT" fit)** — `shots_proxy()` at `:32–49`:
  `dev = fd[fd.date < DEV_END]` (`:38`), Poisson fit of goals on
  `(S−T, T)` using development seasons only (`:39–45`), coefficients then
  applied to all rows. ✓ The printed line (`:48`) is the "0.031 per off-target,
  0.31 per shot on target" quoted in `README.md` and `docs/methodology.md`.
- **Proxy 2 (StatsBomb-calibrated)** — `scripts/xg_proxy_calibrate.py`
  fits non-negative LS to the StatsBomb 2015/16 team-match xG (1,517
  matches). 2015/16 is **before** every evaluation season (dev starts 2016/17,
  val starts 2019/20), so this is not a leak. Written to
  `data/processed/xg_proxy.json`; loaded by `xg_eval.py:56–65` and applied
  identically to all rows. ✓
- **Walk-forward uses only past match shots** — `walk_forward_xg` fits the
  RateModel on `tr = d[(d.date < t) & …]` (`src/sportsq/xg.py:92`), so shots
  enter the rating from past matches only. ✓

**Documented caveat (not a bug):** shots on target include the goals, so
Proxy 1 is partly circular (also flagged in `docs/methodology.md` and the
trials log). Proxy 2 (xG-calibrated) splits SoT/off-target separately but
still reads the SoT count from football-data, which is observed *after* the
match — not a forecasting leak, since the proxy is only ever applied to past
matches in the ratings fit.

**Verdict: OK.** α and proxy coefficients are all development-only; shots
enter ratings only via past matches.

---

## Item 4 — margin removal and metrics

### Margin removal: `src/sportsq/implied.py`


- **Multiplicative** (`:18–20`): `q / q.sum(-1, keepdims=True)`. Sums to 1
  along the outcome axis by construction. ✓
- **Power** (`:33–43`): `k = brentq(λ k: (q**k).sum() − 1.0, 1.0, 10.0)` on
  rows whose raw `q.sum() > 1`; returns `q / q.sum()` when the row is sub-1
  (e.g. after a bad data row); non-finite / invalid rows → NaN (`:27–30`).
  Shrinks longshots more (k > 1). ✓
- **Shin** (`:46–56`): closed form
  `p(z) = (sqrt(z² + 4(1−z) q²/b) − z) / (2(1−z))` with `brentq` solving
  `p(z).sum() = 1` on `z ∈ [0, 0.4]`. ✓ Matches Shin (1992/93).
- All three sum to 1 by construction. There is a unit test to confirm
  (`tests/test_implied.py` — see test-suite output above).

### Metrics: `src/sportsq/metrics.py`

- **Order** (`:11`): `CODES = {"H": 0, "D": 1, "A": 2}`. Encoded by
  `metrics.encode`.
- **RPS** (`:22–27`): `cp, co = np.cumsum(p, 1)[:, :-1], np.cumsum(o, 1)[:, :-1]`;
  `return ((cp − co)**2).sum(1) / (p.shape[1] − 1)`. For 3 outcomes this
  divides by 2, as required (Epstein normalisation). The cumulative uses the
  H → D → A ordering set in `encode`. ✓
- **Paired block bootstrap** (`:45–61`): `d = loss_a − loss_b` is computed
  **pointwise** (so systems are paired), then grouped by `groups`
  (`g = pd.Series(d).groupby(np.asarray(groups))`), summed/sized per group,
  resampled with replacement at the group level (`rng.integers(0, len(sums),
  size=(n_boot, len(sums)))`). The reported mean is `sums[idx].sum(1) /
  counts[idx].sum(1)` — i.e. a proper ratio rather than a biased sum. ✓
- **Group variable in use** — `xg_eval.py:101`
  `week = wf.date.dt.to_period("W").astype(str).to_numpy()` → block by week,
  matching the methodology ("paired block bootstrap by week"). `inplay_eval.py`
  uses `key` (match id) as the block (`compare()` at `:214`), which is
  correct for in-play states that share a match.
- **`calibration_table` / `ece`** (`:64–77`): reliability pooled over H/D/A
  (`.ravel()` at `:66–67`), 10 equal-width bins. ✓

**Verdict: OK.** Margin maths, RPS, and the paired block bootstrap all check out.

---

## Item 5 — betting maths

`src/sportsq/staking.py`:

- **CLV** (`:52–53`): `clv = odds[m, j] / fair_close[m, j] − 1`, where
  `fair_close = 1 / implied(close, method)` (`:42`). This is log-ish
  "edge against the fair close" — i.e. CLV defined **against the margin-free
  closing price**, as the methodology requires. ✓
- **Bet pricing** — bets are placed at **opening** odds (`odds_cols=("open_h",
  "open_d", "open_a")`, `:28`); closing odds are used only to compute CLV
  (`:29, :41–42`). ✓
- **Shrunk Kelly** (`:17–25`): `p* = s·p_model + (1−s)·p_market`, then
  `kelly_fraction(p*, odds)`. Standard Baker & McHale shrinkage. ✓
- **Stake cap** (`:40`): `np.minimum(…, max_stake)` with default `max_stake=0.02`
  (2% of bankroll). Matches methodology.
- **Compounding** (`:62–70`): day-grouped; stakes sized on the bankroll **at
  start of day**, not after the day's P&L. Not a lookahead.
- **ROI / CLV CIs** (`:73–85`): non-parametric bootstrap over bets
  (`rng.choice(r, (n_boot, len(r))).mean(1)`), 95% percentile CI. **This is
  not grouped by week** — it treats each bet as independent. For CLV against
  the close that is probably fine (edge-per-bet), but for flat-stake ROI with
  many bets on the same weekend this understates uncertainty.
  **Suspect, not bug.** Methodology promises paired block bootstrap "for
  every comparison"; here we're bootstrapping a single series, not a
  comparison. Worth asking ChatGPT.

**Verdict: OK with one note** (betting-summary bootstrap is unblocked; the
paired bootstrap in `metrics.paired_bootstrap` is grouped by week, as advertised).

---

## Item 6 — in-play

`scripts/inplay_eval.py`:

- **Holdout refusal** — `LOCKED_SEASONS = {"2324","2425","2526"}`; main raises
  `SystemExit` if `season in LOCKED_SEASONS` (`:41`, `:246–248`).
  **Missing `"2627"`** (see Item 1).
- **Pre-match rates come from the kick-off market, not the closing market** —
  `price_states()` at `:148–180`:
  - `k0 = g[(g.minute == 0) & (g.period == 1)]` (`:154`) selects the minute-0
    state — the kick-off snapshot of the Betfair exchange, not the pre-match
    closing price from football-data.
  - `_, err = inplay.fit_prematch_rates(r0.mkt_h, r0.mkt_a, r0.mkt_over25)` (`:159`)
    — fits each model's λh, λa so the model's own kick-off 1X2 and over-2.5
    match the market. This is the stated design (methodology §In-play →
    Step 6): "Each model's pre-match rates are fitted so that its own
    kick-off prices match the market."
  - Models therefore differ only in **in-play updating**. ✓
- **States within 3 min after a goal are skipped** — `:170`
  `if pd.notna(row.since_goal) and row.since_goal < 3: skipped[...] continue`. ✓
  Reason given in the docstring and in the "Caveats" section of the report:
  the last-traded price can still be pre-goal.
- **Evaluation points** — `EVAL_POINTS = [(0,1),(15,1),(30,1),(45,2),(60,2),(75,2),(85,2),(90,2)]`
  (`:40`). Matches the methodology ("0, 15, 30, HT, 60, 75, 85, 90") and the
  Step 6 report. ✓
- **Over-2.5 settled markets set to 1 for MKT only** (`:197–199`): once
  `hg + ag ≥ 3` the market is closed, so its last-traded price is stale; the
  true probability of "over 2.5" is 1. This is applied **only to MKT**, not
  to the models; models still compute their probability normally. ✓
- **Bootstrap grouping** — `compare()` at `:214` groups by `"key"` (match id);
  `pooled()` at `:220–228` bootstraps the **per-match mean of (a − b)** over
  matches. ✓ Correct for in-play states that share a match.
- **Decision rule revised before any real data** — stated in the docstring
  (`:14–18`) and in the Step 6 report. The original rule ("CI below 0 at most
  minutes") rejected the true model in the synthetic check, as `inplay-plan.md`
  documents.

**Verdict: OK with the Item 1 fix** (add `"2627"` to `LOCKED_SEASONS`).

---

## Item 7 — spec for ChatGPT's independent recompute (→ `review/R2.md`)

Ask ChatGPT to compute the Pinnacle-close RPS without reading our code, then
compare against `reports/baseline_real.md`.

### Expected numbers (from `reports/baseline_real.md`)

- **Full before-holdout set (§ 1 "Margin removal"):** 6 leagues, `date <
  2023-07-01`, Pinnacle close, multiplicative → **RPS 0.1989** on
  **n = 26,051**. Power and Shin agree to 4 dp.
- **Validation subset (§ 2 "Ratings vs market"):** `market_close` → **RPS
  0.2025** on **n = 9,409** (validation seasons 2019/20–2022/23).

### Spec to hand ChatGPT

- **Leagues:** `D1, E0, E1, F1, I1, SP1` (the six used in `baseline_real.py`).
- **Files:** `data/raw/{lg}_{yy}{yy}.csv` for seasons from 2005/06 up to 2022/23
  (so exclude `*_2324.csv`, `*_2425.csv`, `*_2526.csv`, `*_2627.csv`).
- **Row filter:** parse `Date` (football-data uses day-first), keep `date <
  2023-07-01`, drop rows without `FTR` or `PSCH/PSCD/PSCA`.
- **Margin removal:** multiplicative, `q = 1/[PSCH, PSCD, PSCA]; p = q / q.sum()`.
- **RPS:** cumulative in **H, D, A** order (so `FTR` encodes to 0, 1, 2),
  averaged over `(outcomes − 1) = 2` terms per match, then take the mean over
  matches. Outcome one-hot is from `FTR` (`"H"/"D"/"A"`).
- **Print:** `n` and `rps`.

Target: **n ≈ 26,051, RPS ≈ 0.1989**. If ChatGPT also wants the big-5 Shin
number from `reports/xg_eval_shots.md`, restrict to
`D1, E0, F1, I1, SP1` and `2019-07-01 ≤ date < 2023-07-01`, remove the margin
with Shin, expect **n = 7,203, RPS ≈ 0.19768**.

**Verdict:** spec written; recompute is ChatGPT's job.

---

## Summary

| Item | Verdict |
|---|---|
| 1. Holdout lock | **OK** with one minor fix (add `"2627"` to `inplay_eval.LOCKED_SEASONS`) |
| 2. Walk-forward, no lookahead | **OK** |
| 3. xG proxy (α and coefficients dev-only) | **OK** (SoT-includes-goals caveat already in README) |
| 4. Margin removal and metrics | **OK** |
| 5. Betting maths | **OK** (CLV bootstrap is per-bet, not block; note for ChatGPT) |
| 6. In-play | **OK** with the Item 1 fix |
| 7. Independent recompute spec | Spec above; recompute pending |

Nothing that changes a headline number has been fixed. Awaiting `review/R1.md`
and `review/R2.md` before making any code change.
