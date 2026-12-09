# sports-trading: Project Instructions for Claude Code

> Claude Code loads this file automatically. **Start with `docs/HANDOFF_2026-12-09.md`.** It describes the current situation, the priorities and the plan for today.
> Copy-paste prompts for each step are in `interview-prep/smartodds/PROMPTS.md`.

## 1. What this project is

Football forecasting and betting research that takes the market as its starting point (null hypothesis), by Di Liu.
The project treats the betting market as the null hypothesis. It first checks on simulated markets that the pipeline finds known edges and only those, then tests on real data with time-ordered splits and a locked holdout. Read `README.md` (findings and layout) and `docs/methodology.md` (full method) before changing anything.

**Headline result:** Pinnacle's closing price (margin removed) beats every model. The best pre-match model, Dixon–Coles on goals plus a shot proxy, scores RPS 0.2036 against the market's 0.1977, and closes about 21% of the gap left by goals-only Dixon–Coles. A blend gives the model weight ≈ 0. In play, the Betfair market beats every model at every minute.

## 2. Current goal (Wed 9 Dec 2026)

Di has a **screening call with Smartodds** (Iain Gourlay, Quantitative Analyst – Football) at **10:00–11:00 GMT = 18:00–19:00 Shanghai** on Teams.
Today's work supports that call. See the handoff for the tasks:
- **A.** Independent audit of the main claims (leakage, margins, statistics).
- **B.** One small pre-registered analysis: favourite–longshot bias.
- **C.** Interview prep document.

**Freeze code changes 2 hours before the call (16:00 Shanghai).** Tests must pass at the freeze.

## 3. Roles (two-model workflow)

| Who | Role | Edits |
|---|---|---|
| Di | Lead; makes every decision | everything |
| Claude (Claude Code) | Builder: analysis, code, docs, interview prep | `scripts/`, `reports/`, `docs/`, `logs/`, `interview-prep/smartodds/`; `src/` only for a confirmed bug fix |
| ChatGPT (Codex/app) | Independent reviewer; see `AGENTS.md` | `review/` only |

How reviews work: Di saves each review as `review/Rn.md`. When Claude is asked to read one, it answers every point as **FIX / DISAGREE (reason) / DEFER**, fixes the BLOCKERs first, reruns the tests and logs the outcome.

## 4. Rules that matter most in this project

1. **The holdout stays locked.** Matches from 2023-07-01 onwards (football-data 2324+, Betfair 2425) are the locked holdout. Never fit, evaluate, tune, plot or summarise them. Raw holdout files do exist in `data/raw/`, so check every new script filters `date < 2023-07-01`. Only the planned final one-off test may use them, and not today.
2. **No lookahead.** Every feature or rating used for a match may use only data dated strictly before kick-off. Refits are walk-forward (weekly). Parameters such as the xG proxy coefficient and alpha are chosen on development seasons only.
3. **Pre-register before looking.** Before any new analysis, write a dated entry in `logs/trials_log.md` covering the hypotheses, data, split, metric, decision rule and "no tuning on validation". Then run it. Report the result whatever it is.
4. **The market is the benchmark.** Compare against Pinnacle's closing price with the margin removed (`src/sportsq/implied.py`: multiplicative, power or Shin). Use RPS for 1X2, plus log loss and Brier. Calibration and ECE come from `src/sportsq/metrics.py`.
5. **Uncertainty:** paired **block bootstrap by week** (`metrics.py`) for every comparison. State CIs, and treat small differences as ties.
6. **Honesty over results.** A null result with clean methods is a good result. Never present ROI without a CI; prefer CLV as the measure of edge.
7. **Simulation check:** for new methods, check on `src/sportsq/simulate.py` worlds where possible: no edge found in the null world, the injected edge recovered.

## 5. Environment

```bash
cd ~/Library/CloudStorage/Dropbox/DS_projects/sports-trading
source ~/.venvs/sports-trading/bin/activate      # venv is OUTSIDE Dropbox; never create one in this folder
export PYTHONPATH=src
python3 -m pytest -q                              # or: logs/run_tests.sh (logs the run)
```

- Use `python3`; there is no `python` command on this Mac.
- Internet is a **phone hotspot with limited data**. Download nothing large (the Betfair `.tar` files are GBs). Use only data already in `data/`.
- Dropbox may be paused. Commit with git at each milestone (`git add -p` and a clear message). Never commit `data/` or Betfair-licensed files (see `.gitignore`).
- API keys (`FORECAST_ANTHROPIC_KEY` and others) exist in the environment but are **not needed here**. Don't add LLM forecasters to this project: LLMs have seen past match results, so they would leak.

## 6. Working style

- Give a 3–5 line plan before each task. Work in small steps, run everything, and show the key numbers.
- After each meaningful decision, add a line to `logs/trials_log.md` (date, what, why, result).
- Keep the README "Findings" and the methodology in step with any new result (short; no overstated claims).
- Use the project's style for writing: plain words, numbers with CIs, a clear verdict ("promising, not proven").
