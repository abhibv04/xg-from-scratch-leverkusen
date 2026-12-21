"""
Step 4: Final model + domain-shift check.

Part 1: Choose the final model using TOURNAMENT cross-validation only (Leverkusen untouched).
Part 2: Domain-shift check. Does training data change Leverkusen's total xG?
        a) tournaments only            c) Leverkusen only (CV)
        b) tournaments + other Lev. matches (CV)
        d) tournament model + a single "league-level shift" learned on other Lev. matches (CV)
Part 3: How big is the goals-minus-xG gap compared with pure luck? (simulation)

Input : pooled_shots.csv, model_utils.py
Output: leverkusen_xg.csv   (one row per non-penalty shot, with our xG; used in step 5)
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

from model_utils import FEATURES_D, FEATURES_VIS, load_shots, make_model, score

train_df, test_df = load_shots()
print(f"Train: {len(train_df)} shots, {train_df.is_goal.sum()} goals | "
      f"Leverkusen: {len(test_df)} shots, {test_df.is_goal.sum()} goals\n")

# ------------------------------------------------------------------ Part 1
print("PART 1: model selection on tournament CV only (Leverkusen untouched)")
# Listed from SIMPLEST to MOST COMPLEX. Rule: pick the simplest candidate whose CV log loss
# is within TOLERANCE of the best one. Differences smaller than this are treated as noise.
TOLERANCE = 0.002
candidates = {
    "logistic, set D": ("logistic", FEATURES_D, []),
    "logistic, set D + visibility": ("logistic", FEATURES_VIS, []),
    "logistic, set D + visibility + play_pattern": ("logistic", FEATURES_VIS, ["play_pattern"]),
    "boosting, set D + visibility": ("boosting", FEATURES_VIS, []),
}
cv_rows = []
for name, (kind, nums, cats) in candidates.items():
    cols = nums + cats
    oof = np.zeros(len(train_df))
    for tr, te in GroupKFold(n_splits=5).split(train_df, train_df.is_goal, train_df.match_id):  #Split across train set, and make sure to group by match ID, so that all shots in a single match stay together (context maintained)
        m = make_model(kind, nums, cats).fit(train_df.iloc[tr][cols], train_df.iloc[tr].is_goal)
        oof[te] = m.predict_proba(train_df.iloc[te][cols])[:, 1]  #Out of fold validation- Helps us to understand how the model performs on brand new unseen data (Test set) [:1]sets the probab class that shot ends in a goal
    ll, br, auc = score(train_df.is_goal, oof)
    cv_rows.append({"candidate": name, "cv_logloss": ll, "cv_brier": br, "cv_auc": auc})
cv = pd.DataFrame(cv_rows)
print(cv.round(4).to_string(index=False))
best_ll = cv.cv_logloss.min()
chosen_idx = int(np.argmax((cv.cv_logloss <= best_ll + TOLERANCE).values))   # first = simplest
chosen_name = cv.candidate[chosen_idx]
FINAL_KIND, FINAL_NUMS, FINAL_CATS = candidates[chosen_name]
FINAL_COLS = FINAL_NUMS + FINAL_CATS
print(f"-> Rule: simplest model within {TOLERANCE} of the best CV log loss. Chosen: {chosen_name}\n")

# ------------------------------------------------------------------ Part 2
print("PART 2: domain-shift check (evaluated on Leverkusen, grouped by match)")
#Our model's xg was trained on tournament data, and that is why the xG is lesser than SB? Let's train 4 versions and score each on Leverkusen's shots.
y_lev = test_df.is_goal.values
X_lev = test_df[FINAL_COLS]
results = {}

# (a) tournaments only
m_a = make_model(FINAL_KIND, FINAL_NUMS, FINAL_CATS).fit(train_df[FINAL_COLS], train_df.is_goal)
p_a = m_a.predict_proba(X_lev)[:, 1]
results["a) tournaments only"] = p_a

# (b), (c), (d) use cross-validation over Leverkusen matches. For each of the 5 folds, train on tournament+ Leverkusen's matches not in that fold, then predict the held out matches
p_b, p_c, p_d = (np.zeros(len(test_df)) for _ in range(3))
for tr, te in GroupKFold(n_splits=5).split(test_df, y_lev, test_df.match_id):
    lev_tr, lev_te = test_df.iloc[tr], test_df.iloc[te]
    # (b) tournaments + the other Leverkusen matches
    comb = pd.concat([train_df, lev_tr])
    p_b[te] = make_model(FINAL_KIND, FINAL_NUMS, FINAL_CATS).fit(comb[FINAL_COLS], comb.is_goal) \
        .predict_proba(lev_te[FINAL_COLS])[:, 1]
    # (c) Leverkusen matches only
    p_c[te] = make_model(FINAL_KIND, FINAL_NUMS, FINAL_CATS).fit(lev_tr[FINAL_COLS], lev_tr.is_goal) \
        .predict_proba(lev_te[FINAL_COLS])[:, 1]
    # (d) tournament model + one shift in log-odds, set so the training-fold totals match goals
    base = m_a.predict_proba(lev_tr[FINAL_COLS])[:, 1]
    f = lambda d: expit(logit(np.clip(base, 1e-6, 1 - 1e-6)) + d).sum() - lev_tr.is_goal.sum()
    #np.clip- makes sure the limit is bounds, preventing inf values.
    #logit()+d- adds a log odds- (p/1-p)+d (a constant); expit- a sigmoid function which shifts the log odds agsin between 0 and 1.
    #sum this value up and subtract lev tr. is goal. our predicted xG minues the lev tr xg, which is the actual xg
    delta = brentq(f, -3, 3) #For the de;ta constant, use the brent root to find the exact shift between -3 and 3
    p_d[te] = expit(logit(np.clip(m_a.predict_proba(lev_te[FINAL_COLS])[:, 1], 1e-6, 1 - 1e-6)) + delta)
results["b) tournaments + other Lev. matches"] = p_b
results["c) Leverkusen only"] = p_c
results["d) tournament model + league shift"] = p_d

rows = []
for name, p in results.items():
    ll, br, auc = score(y_lev, p)
    rows.append({"training data": name, "log_loss": ll, "brier": br, "auc": auc, "total_xg_both_teams": p.sum()})
ll, br, auc = score(y_lev, test_df.shot_statsbomb_xg)
rows.append({"training data": "StatsBomb xG (reference)", "log_loss": ll, "brier": br,
             "auc": auc, "total_xg_both_teams": test_df.shot_statsbomb_xg.sum()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"Actual non-penalty goals (both teams combined): {y_lev.sum()}\n")

# ------------------------------------------------------------------ Part 3-- 10,000-season Monte Carlo simulation
print("PART 3: is 'goals minus xG' bigger than luck? (10,000 simulated seasons, per team)")
rng = np.random.default_rng(0)
TEAM = "Bayer Leverkusen"
for group_name, mask in [("Leverkusen's shots", (test_df.team == TEAM).values),
                         ("Opponents' shots  ", (test_df.team != TEAM).values)]:
    for name, p_all in [("our model", p_a), ("StatsBomb", test_df.shot_statsbomb_xg.values)]: #Pulling SB's xG value and my xG value side by side
        p, goals = p_all[mask], y_lev[mask].sum()
        sims = (rng.random((10_000, len(p))) < p).sum(axis=1) 
        #p is the xg of the shots taken in array. A random number is taken and compared with this xGvalue. it scores if this value is less than the xg (p). for a xg of 0.10, the probability that a random number b/w 0 and 1 will be below 0.10 is exactly 10%; thus, it is more likely to be lesser than p when the p value is higher, like 0.80
        # We are simulating the same shots 10k times to find out if those same chancesconvert or not?
        # A shot's xG value (both mine and SB's) is compared with a random value,
        gap, sd = goals - p.sum(), sims.std() #how much would a team deviate from its xG? (S.D)
        print(f"  {group_name} | {name:9s} goals={goals:3d}  xG={p.sum():5.1f}  gap={gap:+5.1f}  "
              f"luck SD={sd:4.1f}  gap/SD={gap / sd:+.2f}  P(>= actual by chance)={(sims >= goals).mean():.1%}")

# ------------------------------------------------------------------ Save for step 5
out = test_df[["match_id", "match_date", "home_team", "away_team", "team", "player", "minute",
               "x", "y", "distance", "angle", "shot_body_part", "is_goal", "shot_statsbomb_xg"]].copy()
out["my_xg"] = p_a
out.to_csv("leverkusen_xg.csv", index=False)
print("\nSaved leverkusen_xg.csv (xG from model a: trained on tournaments only)")