"""
Step 6a: Download the FULL 2015/16 league seasons from StatsBomb open data
(Premier League, La Liga, Serie A, Ligue 1) as one shots table.

These are complete 20-team seasons (~380 matches each), unlike the club-specific slices elsewhere
in the open data. They are the "league football" training data for step 6b.

Resumable: every chunk of 95 matches is cached in league_cache/, so an interrupted run
continues where it stopped. Output: league_shots.csv
"""
import os
import pandas as pd
from statsbombpy import sb
from shots_lib import extract_shots

LEAGUES = [  # (label, competition_id, season_id)
    ("Premier League 2015/16", 2, 27),
    ("La Liga 2015/16", 11, 27),
    ("Serie A 2015/16", 12, 27),
    ("Ligue 1 2015/16", 7, 27),
]
CHUNK = 95
os.makedirs("league_cache", exist_ok=True)

tables = []
for label, comp_id, season_id in LEAGUES:
    n_matches = len(sb.matches(competition_id=comp_id, season_id=season_id))
    for start in range(0, n_matches, CHUNK):
        stop = min(start + CHUNK, n_matches)
        path = f"league_cache/{label.replace('/', '-').replace(' ', '_')}_{start}_{stop}.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"[cached]   {label} matches {start}-{stop}: {len(df)} shots", flush=True)
        else:
            df = extract_shots(comp_id, season_id, label, workers=8, match_slice=(start, stop))
            df.to_csv(path, index=False)
            print(f"[download] {label} matches {start}-{stop}: {len(df)} shots", flush=True)
        tables.append(df)

league = pd.concat(tables, ignore_index=True)
league.to_csv("league_shots.csv", index=False)
assert "goal_visible_frac" in league.columns
print("\nLeague table:", league.shape)
print(league.groupby("competition").agg(
    matches=("match_id", "nunique"), shots=("is_goal", "size"), goals=("is_goal", "sum"),
    penalties=("is_penalty", "sum")).to_string())