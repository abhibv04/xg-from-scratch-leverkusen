"""
Step 3a: Build ONE pooled shots table from several StatsBomb open-data competitions.

Each competition is cached to shots_cache/<label>.csv, so a re-run only downloads
what is missing. To add a competition, add one line to COMPETITIONS and re-run.

Output: pooled_shots.csv
"""
import os
import pandas as pd
from shots_lib import extract_shots

# (label, competition_id, season_id)  - IDs come from sb.competitions()
COMPETITIONS = [
    ("Leverkusen 2023/24", 9, 281),
    ("World Cup 2018", 43, 3),
    ("World Cup 2022", 43, 106),
    ("Euro 2020", 55, 43),
    ("Euro 2024", 55, 282),
    ("AFCON 2023", 1267, 107),
    ("Copa America 2024", 223, 282),
]

os.makedirs("shots_cache", exist_ok=True)
tables = []
for label, comp_id, season_id in COMPETITIONS:
    path = f"shots_cache/{label.replace('/', '-').replace(' ', '_')}.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"[cached] {label}: {len(df)} shots")
    else:
        print(f"[download] {label} ...", flush=True)
        df = extract_shots(comp_id, season_id, label)
        df.to_csv(path, index=False)
        print(f"           {len(df)} shots saved", flush=True)
    tables.append(df)

pooled = pd.concat(tables, ignore_index=True)
pooled.to_csv("pooled_shots.csv", index=False)

print("\nPooled table:", pooled.shape)
print(pooled.groupby("competition").agg(
    shots=("is_goal", "size"), goals=("is_goal", "sum"),
    penalties=("is_penalty", "sum")).to_string())