"""Per-team xG for every StatsBomb open-data match listed in
data/processed/statsbomb_matches.csv (2015/16 Premier League, La Liga, Serie A,
Ligue 1), summed from shot-level statsbomb_xg.  Used by
scripts/xg_proxy_calibrate.py.  Attribute StatsBomb when using this data.

    python scripts/fetch_statsbomb_xg.py      # ~1 minute with 24 parallel downloads
Output: data/external/statsbomb_team_xg_1516.csv
"""
import concurrent.futures as cf
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/{}.json"


def one(r):
    with urllib.request.urlopen(BASE.format(r.match_id), timeout=60) as f:
        ev = json.load(f)
    out = {"match_id": r.match_id}
    for side in ("h", "a"):
        # away side = whichever team is not the home team (names can differ between files)
        keep = (lambda t: t == r.home) if side == "h" else (lambda t: t != r.home)
        s = [e for e in ev if e["type"]["name"] == "Shot" and e["period"] <= 4 and keep(e["team"]["name"])]
        out[f"{side}xg"] = sum(e["shot"]["statsbomb_xg"] for e in s)
        out[f"{side}npxg"] = sum(e["shot"]["statsbomb_xg"] for e in s if e["shot"]["type"]["name"] != "Penalty")
        out[f"{side}shots"] = len(s)
        out[f"{side}sot"] = sum(e["shot"]["outcome"]["name"] in ("Goal", "Saved", "Saved To Post") for e in s)
    return out


def main():
    m = pd.read_csv(ROOT / "data/processed/statsbomb_matches.csv")
    with cf.ThreadPoolExecutor(24) as ex:
        rows = list(ex.map(one, m.itertuples()))
    out = m.merge(pd.DataFrame(rows), on="match_id")
    path = ROOT / "data/external/statsbomb_team_xg_1516.csv"
    out.to_csv(path, index=False)
    print(f"saved {len(out)} matches to {path}")


if __name__ == "__main__":
    main()
