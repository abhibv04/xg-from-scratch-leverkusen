"""
Step 3b: Add features one group at a time and compare two model types.

Two kinds of evaluation:
  1. CV (tournaments): 5-fold cross-validation grouped by match, on tournament shots only.
  2. Leverkusen test : fit on ALL tournament shots, predict Leverkusen 2023/24 (never seen in training).

Input : pooled_shots.csv (from 03a)
Output: experiment_results.csv, final_calibration.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import calibration_curve

LEVERKUSEN = "Leverkusen 2023/24"

# 1. Load and filter --------------------------------------------------------
shots = pd.read_csv("pooled_shots.csv")
shots = shots[(shots["is_penalty"] == 0) & (shots["period"] < 5)].reset_index(drop=True)  # no penalties / shootouts
train_df = shots[shots["competition"] != LEVERKUSEN].reset_index(drop=True)
test_df = shots[shots["competition"] == LEVERKUSEN].reset_index(drop=True)
print(f"Train (tournaments): {len(train_df)} shots, {train_df.is_goal.sum()} goals")
print(f"Test  (Leverkusen) : {len(test_df)} shots, {test_df.is_goal.sum()} goals\n")

# 2. Feature sets: each one ADDS to the previous --------------------------------
NUMERIC = {
    "A: distance + angle": ["distance", "angle"],
    "B: + header, free kick": ["is_header", "is_free_kick"],
    "C: + pressure, first-time": ["under_pressure", "first_time"],
    "D: + freeze frame": [ "n_def_in_triangle", "gk_dist_to_goal"],
}
CATEGORICAL_LAST = ["play_pattern"]          # added in set E


def feature_sets():
    sets, cols = {}, []
    for name, new_cols in NUMERIC.items():
        cols = cols + new_cols
        sets[name] = (list(cols), [])
    sets["E: + play pattern"] = (list(cols), CATEGORICAL_LAST)
    return sets


def make_model(kind, num_cols, cat_cols):
    num_pipe = (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
                if kind == "logistic" else SimpleImputer(strategy="median", add_indicator=True))
    parts = [("num", num_pipe, num_cols)]
    if cat_cols:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    pre = ColumnTransformer(parts)  
    if kind == "logistic":
        clf = LogisticRegression(C=1, max_iter=1000)
    else:
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                             l2_regularization=1.0, random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def score(y, p):
    return log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), brier_score_loss(y, p), roc_auc_score(y, p)


# 3. Run all experiments ---------------------------------------------------------
rows, best = [], {}
for set_name, (num_cols, cat_cols) in feature_sets().items():
    for kind in ["logistic", "boosting"]:
        all_cols = num_cols + cat_cols
        # (1) grouped CV on tournaments
        oof = np.zeros(len(train_df))
        for tr, te in GroupKFold(n_splits=5).split(train_df, train_df.is_goal, train_df.match_id):
            m = make_model(kind, num_cols, cat_cols)
            m.fit(train_df.iloc[tr][all_cols], train_df.iloc[tr].is_goal)
            oof[te] = m.predict_proba(train_df.iloc[te][all_cols])[:, 1]
        cv_ll, cv_br, cv_auc = score(train_df.is_goal, oof)
        # (2) fit on all tournaments, test on Leverkusen
        m = make_model(kind, num_cols, cat_cols)
        m.fit(train_df[all_cols], train_df.is_goal)
        p_lev = m.predict_proba(test_df[all_cols])[:, 1]
        lv_ll, lv_br, lv_auc = score(test_df.is_goal, p_lev)
        rows.append({"features": set_name, "model": kind,
                     "cv_logloss": cv_ll, "cv_auc": cv_auc,
                     "lev_logloss": lv_ll, "lev_brier": lv_br, "lev_auc": lv_auc,
                     "lev_total_xg": p_lev.sum()})
        best[(set_name, kind)] = p_lev

res = pd.DataFrame(rows)

# 4. Benchmarks ------------------------------------------------------------------
sb_tr = score(train_df.is_goal, train_df.shot_statsbomb_xg)
sb_te = score(test_df.is_goal, test_df.shot_statsbomb_xg)
naive_tr = score(train_df.is_goal, np.full(len(train_df), train_df.is_goal.mean()))
naive_te = score(test_df.is_goal, np.full(len(test_df), train_df.is_goal.mean()))
print("Benchmarks (log loss / AUC):")
print(f"  Naive       CV-set {naive_tr[0]:.3f}/{naive_tr[2]:.3f}   Leverkusen {naive_te[0]:.3f}/{naive_te[2]:.3f}")
print(f"  StatsBomb   CV-set {sb_tr[0]:.3f}/{sb_tr[2]:.3f}   Leverkusen {sb_te[0]:.3f}/{sb_te[2]:.3f}\n")

print(res.round(4).to_string(index=False))
print(f"\nLeverkusen actual goals: {test_df.is_goal.sum()}   StatsBomb total xG: {test_df.shot_statsbomb_xg.sum():.1f}")
res.to_csv("experiment_results.csv", index=False)

# 5. Calibration plot for the best Leverkusen log loss ---------------------------
top = res.sort_values("lev_logloss").iloc[0]
key = (top["features"], top["model"])
print(f"\nBest on Leverkusen: {key[0]} / {key[1]}")
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for name, p in [(f"My model ({key[1]})", best[key]), ("StatsBomb xG", test_df.shot_statsbomb_xg)]:
    frac, mean_p = calibration_curve(test_df.is_goal, p, n_bins=6, strategy="quantile")
    ax.plot(mean_p, frac, marker="o", label=name)
ax.plot([0, 0.5], [0, 0.5], "k--", label="Perfect")
ax.set_xlabel("Predicted xG")
ax.set_ylabel("Observed goal rate")
ax.set_title("Calibration on Leverkusen 2023/24")
ax.legend()
plt.tight_layout()
plt.savefig("final_calibration.png", dpi=150)

test_df["my_xg"] = best[key]
print(test_df.sort_values("my_xg", ascending=False)[["player", "minute", "distance", "angle", "my_xg", "is_goal"]]
      .query("is_goal == 0").head(10))