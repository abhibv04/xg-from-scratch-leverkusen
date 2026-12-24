"""
Step 6b: THE FIX - does league training data repair the tournament model's level problem?

Regimes compared (listed simplest -> most complex):
  T       tournament-trained model, unchanged (the model we already have)
  T+shift T + one log-odds shift learned from LEAGUE goals (not Leverkusen's)
  T+Platt T + shift AND slope learned from league data
  L-log   logistic regression trained on league data only
  TL-log  logistic on tournaments + league, with an 'is_league' flag
  L-boost gradient boosting on league data only
  TL-boost boosting on tournaments + league, with an 'is_league' flag

Selection : leave-one-LEAGUE-out CV on the 2015/16 leagues (train on 3 leagues, test on the 4th).
            Rule: simplest regime within TOLERANCE of the best CV log loss.
Final test: fit on tournaments + all 4 leagues, score Leverkusen 2023/24 ONCE (never trained on).

Input : pooled_shots.csv (03a), league_shots.csv (06a), model_utils.py
Output: league_cv_results.csv, leverkusen_holdout_results.csv, leverkusen_xg_v2.csv
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from model_utils import (FEATURES_VIS, calibration_fit, load_league, load_shots,
                         logit_clipped, make_model, score)

TOLERANCE = 0.002
TEAM = "Bayer Leverkusen"
tour, lev = load_shots()
league = load_league()
tour["is_league"], league["is_league"], lev["is_league"] = 0, 1, 1
FEAT, FEAT_FLAG = FEATURES_VIS, FEATURES_VIS + ["is_league"]

# ------------------------------------------------------------ data check
print("DATA CHECK (non-penalty, in-play shots)")
rows = []
for name, d in [("Tournaments", tour), ("Leagues 2015/16", league), ("Leverkusen 2023/24", lev)]:
    rows.append({"dataset": name, "shots": len(d), "goals": int(d.is_goal.sum()),
                 "conversion": d.is_goal.mean(), "mean_dist": d.distance.mean(),
                 "header_share": d.is_header.mean(), "goals/SB_xG": d.is_goal.sum() / d.shot_statsbomb_xg.sum()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("   (goals/SB_xG near 1.0 = StatsBomb's xG is calibrated on that dataset)\n")

# ------------------------------------------------------------ regimes
tour_model = make_model("logistic", FEAT).fit(tour[FEAT], tour.is_goal)   # same for every fold


def fit_shift(p, y):
    f = lambda d: expit(logit_clipped(p) + d).sum() - y.sum()
    return brentq(f, -3, 3)


def predict_regime(regime, lg_train, target): #regime name, league data the regime may need to learn from, and the target: the data which is to be predicted
    """Fit `regime` using tournaments + lg_train (league rows) and predict `target` rows."""
    y_lg = lg_train.is_goal.values #Actual output of the league training rows
    if regime == "T":
        return tour_model.predict_proba(target[FEAT])[:, 1]
    if regime in ("T+shift", "T+Platt"):
        p_lg = tour_model.predict_proba(lg_train[FEAT])[:, 1]
        p_t = tour_model.predict_proba(target[FEAT])[:, 1]
        if regime == "T+shift":
            return expit(logit_clipped(p_t) + fit_shift(p_lg, y_lg))
        platt = LogisticRegression(penalty=None, max_iter=1000).fit(logit_clipped(p_lg).reshape(-1, 1), y_lg)
        return platt.predict_proba(logit_clipped(p_t).reshape(-1, 1))[:, 1]
    if regime in ("L-log", "L-boost"):
        kind = "logistic" if regime == "L-log" else "boosting"
        return make_model(kind, FEAT).fit(lg_train[FEAT], y_lg).predict_proba(target[FEAT])[:, 1]
    if regime in ("TL-log", "TL-boost"):
        kind = "logistic" if regime == "TL-log" else "boosting"
        both = pd.concat([tour, lg_train])
        return make_model(kind, FEAT_FLAG).fit(both[FEAT_FLAG], both.is_goal).predict_proba(target[FEAT_FLAG])[:, 1]
    raise ValueError(regime)


REGIMES = ["T", "T+shift", "T+Platt", "L-log", "TL-log", "L-boost", "TL-boost"]   # simplest -> complex

# ------------------------------------------------------------ selection: leave-one-league-out
print("SELECTION: leave-one-league-out CV on 2015/16 leagues (train on 3 leagues, test on the 4th)")
oof = {r: np.zeros(len(league)) for r in REGIMES}
for tr, te in LeaveOneGroupOut().split(league, league.is_goal, league.competition):
    for r in REGIMES:
        oof[r][te] = predict_regime(r, league.iloc[tr], league.iloc[te])
y = league.is_goal.values
cv_rows = []
for r in REGIMES:
    ll, br, auc = score(y, oof[r])
    icpt, slope = calibration_fit(y, oof[r])
    cv_rows.append({"regime": r, "log_loss": ll, "brier": br, "auc": auc,
                    "calib_intercept": icpt, "calib_slope": slope, "xG/goals": oof[r].sum() / y.sum()})
cv = pd.DataFrame(cv_rows)
cv.to_csv("league_cv_results.csv", index=False)
print(cv.round(4).to_string(index=False))
best = cv.log_loss.min()
chosen = cv.regime[int(np.argmax((cv.log_loss <= best + TOLERANCE).values))]
print(f"-> Rule: simplest regime within {TOLERANCE} of the best CV log loss. Chosen: {chosen}\n")

# ------------------------------------------------------------ final: Leverkusen, scored once
print("HOLD-OUT: fit on tournaments + all 4 leagues, score Leverkusen 2023/24 once")
is_lev = (lev.team == TEAM).values
yl = lev.is_goal.values
hold_rows, preds = [], {}
for r in REGIMES:
    p = predict_regime(r, league, lev)
    preds[r] = p
    ll, br, auc = score(yl, p)
    icpt, slope = calibration_fit(yl, p)
    hold_rows.append({"regime": r + ("  <- chosen" if r == chosen else ""), "log_loss": ll, "auc": auc,
                      "calib_intercept": icpt, "calib_slope": slope,
                      "Lev_xG": p[is_lev].sum(), "Opp_xG": p[~is_lev].sum()})
sb_p = lev.shot_statsbomb_xg.values
ll, br, auc = score(yl, sb_p)
icpt, slope = calibration_fit(yl, sb_p)
hold_rows.append({"regime": "StatsBomb (reference)", "log_loss": ll, "auc": auc, "calib_intercept": icpt,
                  "calib_slope": slope, "Lev_xG": sb_p[is_lev].sum(), "Opp_xG": sb_p[~is_lev].sum()})
hold = pd.DataFrame(hold_rows)
hold.to_csv("leverkusen_holdout_results.csv", index=False)
print(hold.round(3).to_string(index=False))
print(f"Actual non-penalty goals: Leverkusen {int(yl[is_lev].sum())}, opponents {int(yl[~is_lev].sum())}\n")

# ------------------------------------------------------------ save for the season analysis
out = lev[["match_id", "match_date", "home_team", "away_team", "team", "player", "minute",
           "x", "y", "distance", "angle", "shot_body_part", "is_goal", "shot_statsbomb_xg"]].copy()
out["my_xg_tournament"] = preds["T"]
out["my_xg_final"] = preds[chosen]
out["final_regime"] = chosen
out.to_csv("leverkusen_xg_v2.csv", index=False)
print("Saved leverkusen_xg_v2.csv (columns: my_xg_tournament = old model, my_xg_final = chosen model)")