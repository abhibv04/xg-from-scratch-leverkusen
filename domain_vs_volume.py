"""
Step 7: Is the gain from LEAGUE data, or just from MORE data?

Control experiment. Same model, same features; only the training data changes:
  tournaments        : 7.5k shots from World Cups/Euros/AFCON/Copa
  league, same size  : 7.5k shots sampled from the 2015/16 leagues  <- isolates "league-ness"
  league, full       : all league shots available                   <- adds volume
plus a learning curve: boosting trained on 1k ... full league data.

Two tests: leave-one-league-out CV on the leagues, and the Leverkusen 2023/24 hold-out.
Input : pooled_shots.csv, league_shots.csv, model_utils.py
Output: domain_vs_volume.csv, learning_curve.csv
"""
import numpy as np
import pandas as pd
from model_utils import FEATURES_VIS, load_league, load_shots, make_model, score

FEAT = FEATURES_VIS
tour, lev = load_shots()
league = load_league()
N_TOUR = len(tour)
SEEDS = [0, 1, 2]
is_lev = (lev.team == "Bayer Leverkusen").values


def fit_predict(kind, train, test):
    return make_model(kind, FEAT).fit(train[FEAT], train.is_goal).predict_proba(test[FEAT])[:, 1]


def run(kind, source, n):
    """Mean over seeds of (league-CV log loss, Leverkusen log loss, Leverkusen team xG)."""
    out = []
    for seed in (SEEDS if (source == "league" and n) else [0]):
        # leave-one-league-out
        oof_p, oof_y = [], []
        for comp in league.competition.unique():
            test = league[league.competition == comp]
            pool = tour if source == "tour" else league[league.competition != comp]
            train = pool.sample(n, random_state=seed) if (n and source == "league") else pool
            oof_p.append(fit_predict(kind, train, test)); oof_y.append(test.is_goal.values)
        cv_ll = score(np.concatenate(oof_y), np.concatenate(oof_p))[0]
        # Leverkusen hold-out
        pool = tour if source == "tour" else league
        train = pool.sample(n, random_state=seed) if (n and source == "league") else pool
        p = fit_predict(kind, train, lev)
        out.append((cv_ll, score(lev.is_goal.values, p)[0], p[is_lev].sum()))
    return np.mean(out, axis=0), np.std([o[1] for o in out])


rows = []
plan = [("logistic", "tour", None, f"tournaments ({N_TOUR:,})"),
        ("logistic", "league", N_TOUR, f"league, same size ({N_TOUR:,})"),
        ("logistic", "league", None, "league, full"),
        ("boosting", "tour", None, f"tournaments ({N_TOUR:,})"),
        ("boosting", "league", N_TOUR, f"league, same size ({N_TOUR:,})"),
        ("boosting", "league", None, "league, full")]
for kind, source, n, label in plan:
    (cv_ll, lev_ll, lev_xg), sd = run(kind, source, n)
    rows.append({"model": kind, "training data": label, "league CV log loss": cv_ll,
                 "Leverkusen log loss": lev_ll, "Lev xG": lev_xg, "seed SD (Lev)": sd})
    print(f"done: {kind:8s} {label}", flush=True)
print("\nDOMAIN vs VOLUME")
res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))

print("\nLEARNING CURVE (boosting, league data)")
lc = []
for n in [1000, 2500, 5000, 7509, 15000, 25000, None]:
    (cv_ll, lev_ll, lev_xg), sd = run("boosting", "league", n, )
    lc.append({"train size": n if n else "full", "league CV log loss": cv_ll,
               "Leverkusen log loss": lev_ll, "Lev xG": lev_xg})
    print(f"done: n={n}", flush=True)
print(pd.DataFrame(lc).round(4).to_string(index=False))
res.to_csv("domain_vs_volume.csv", index=False)
pd.DataFrame(lc).to_csv("learning_curve.csv", index=False)   # Can be used to make charts later, to understand details much better.