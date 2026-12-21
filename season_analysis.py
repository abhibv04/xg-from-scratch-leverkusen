"""
Step 5: Leverkusen 2023/24 - was the unbeaten season deserved?

Method (the standard "xG match simulation"):
  1. For each match, every shot has an xG = probability it scores.
  2. The number of goals each side scores is the sum of independent shot outcomes
     (a Poisson-binomial distribution, computed EXACTLY, no random sampling).
  3. That gives P(win), P(draw), P(loss) for Leverkusen in that match.
  4. Across 34 matches: expected points, and P(unbeaten) = product of (1 - P(loss)).

Three "lenses" on the same shots, because they disagree about the level of finishing:
  - ours        : our tournament-trained model
  - statsbomb   : StatsBomb's own xG
  - ours+shift  : our model shifted so total xG = total goals over the season (league-level calibration)

Input : leverkusen_xg.csv (from 04), pooled_shots.csv
Output: leverkusen_match_xg.csv
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from statsbombpy import sb

TEAM = "Bayer Leverkusen"
PEN_XG = 0.78            # fixed value for penalties, all lenses
N_SIMS = 20_000

# ------------------------------------------------------------------ data
shots = pd.read_csv("leverkusen_xg.csv")                          # non-penalty, both teams
pooled = pd.read_csv("pooled_shots.csv")
pens = pooled[(pooled.competition == "Leverkusen 2023/24") & (pooled.is_penalty == 1)].copy()
pens["my_xg"] = pens["shot_statsbomb_xg"] = PEN_XG

# league-level shift for the third lens: one log-odds offset so total xG == total goals
f = lambda d: expit(logit(np.clip(shots.my_xg, 1e-6, 1 - 1e-6)) + d).sum() - shots.is_goal.sum()
delta = brentq(f, -3, 3)
shots["ours_shift"] = expit(logit(np.clip(shots.my_xg, 1e-6, 1 - 1e-6)) + delta)
pens["ours_shift"] = PEN_XG
print(f"League-level shift applied for lens 3: {delta:+.3f} log-odds\n")

cols = ["match_id", "team", "is_goal", "my_xg", "shot_statsbomb_xg", "ours_shift"]
allshots = pd.concat([shots[cols], pens[cols]], ignore_index=True)
LENSES = {"ours": "my_xg", "statsbomb": "shot_statsbomb_xg", "ours+shift": "ours_shift"}

matches = sb.matches(competition_id=9, season_id=281)[
    ["match_id", "match_date", "match_week", "home_team", "away_team", "home_score", "away_score"]
].sort_values("match_date").reset_index(drop=True)


def goals_pmf(p):
    """Exact distribution of the number of goals from independent shots with probabilities p."""
    pmf = np.array([1.0])
    for pi in p:
        pmf = np.convolve(pmf, [1 - pi, pi])
    return pmf  #Returns an array of exact goal probabilities, where index i is the probability of scoring i goals


def result_probs(p_for, p_against):
    a, b = goals_pmf(p_for), goals_pmf(p_against)  
    win = sum(a[i] * b[:i].sum() for i in range(len(a)))  # Calculates probability of LEV scoring i times and opp scoring until i times. for eg: LEV scores 2: Prob[LEV scores 2] * Prob[OPP scores 0 + OPP scores 1]
    draw = sum(a[i] * b[i] for i in range(min(len(a), len(b)))) #When both LEV goals and Opp's are equal
    return win, draw, 1 - win - draw


# ------------------------------------------------------------------ per-match table
rows = []
for _, m in matches.iterrows():
    home = m.home_team == TEAM
    gf, ga = (m.home_score, m.away_score) if home else (m.away_score, m.home_score)
    row = {"match_id": m.match_id, "date": m.match_date, "opponent": m.away_team if home else m.home_team,
           "venue": "H" if home else "A", "goals_for": gf, "goals_against": ga,
           "actual_pts": 3 if gf > ga else (1 if gf == ga else 0)}
    s = allshots[allshots.match_id == m.match_id]
    for lens, col in LENSES.items():
        pf, pa = s[s.team == TEAM][col].values, s[s.team != TEAM][col].values
        w, d, l = result_probs(pf, pa)
        row.update({f"xg_for_{lens}": pf.sum(), f"xg_against_{lens}": pa.sum(),
                    f"p_win_{lens}": w, f"p_draw_{lens}": d, f"p_loss_{lens}": l,
                    f"exp_pts_{lens}": 3 * w + d})
    rows.append(row)
M = pd.DataFrame(rows)
M.to_csv("leverkusen_match_xg.csv", index=False)

# ------------------------------------------------------------------ season summary
print(f"Actual: {int((M.actual_pts == 3).sum())}W {int((M.actual_pts == 1).sum())}D "
      f"{int((M.actual_pts == 0).sum())}L = {M.actual_pts.sum()} points, "
      f"{M.goals_for.sum()} goals for / {M.goals_against.sum()} against\n")

rng = np.random.default_rng(0)
summary = []
for lens in LENSES:
    pw, pdr, pl = M[f"p_win_{lens}"].values, M[f"p_draw_{lens}"].values, M[f"p_loss_{lens}"].values
    # simulate whole seasons: draw one result per match from that match's W/D/L probabilities
    u = rng.random((N_SIMS, len(M)))
    pts = np.where(u < pw, 3, np.where(u < pw + pdr, 1, 0))
    season_pts = pts.sum(axis=1)
    unbeaten_sim = (pts > 0).all(axis=1).mean()
    summary.append({
        "lens": lens,
        "xG for": M[f"xg_for_{lens}"].sum(), "xG against": M[f"xg_against_{lens}"].sum(),
        "exp. points": M[f"exp_pts_{lens}"].sum(),
        "pts 5-95%": f"{np.percentile(season_pts, 5):.0f}-{np.percentile(season_pts, 95):.0f}",
        "P(>=90 pts)": (season_pts >= M.actual_pts.sum()).mean(),
        "P(unbeaten)": np.prod(1 - pl),            # exact
        "P(unbeaten) sim check": unbeaten_sim,
    })
S = pd.DataFrame(summary)
print(S.round(3).to_string(index=False))
print("\nP(unbeaten) = chance of 34 matches without a loss GIVEN how each match's chances played out.\n")

# ------------------------------------------------------------------ closest calls
M["biggest_escape"] = M["p_loss_statsbomb"]
print("Matches where Leverkusen were most likely to have LOST (StatsBomb xG lens):")
cols_show = ["date", "opponent", "venue", "goals_for", "goals_against", "xg_for_statsbomb",
             "xg_against_statsbomb", "p_loss_statsbomb", "p_loss_ours"]
print(M.sort_values("biggest_escape", ascending=False).head(6)[cols_show].round(2).to_string(index=False))

# ------------------------------------------------------------------ late goals
late = shots[(shots.team == TEAM) & (shots.minute >= 85)]
print(f"\nLate shots (85th minute onwards), Leverkusen non-penalty: {len(late)} shots, "
      f"{int(late.is_goal.sum())} goals")
print(f"  xG on those shots: ours {late.my_xg.sum():.1f} | StatsBomb {late.shot_statsbomb_xg.sum():.1f}")
rest = shots[(shots.team == TEAM) & (shots.minute < 85)]
print(f"  Rest of match    : {len(rest)} shots, {int(rest.is_goal.sum())} goals, "
      f"StatsBomb xG {rest.shot_statsbomb_xg.sum():.1f}")
print("\nSaved leverkusen_match_xg.csv")