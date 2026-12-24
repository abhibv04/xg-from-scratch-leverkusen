"""
model_utils.py - shared helpers for the modelling scripts (04 onwards).
Same logic as in 03b, moved here so it can be imported.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.special import logit

warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn deprecation noise

LEVERKUSEN = "Leverkusen 2023/24"

# Feature set D from step 3: the final choice (see 04 for why)
FEATURES_D = ["distance", "angle", "is_header", "is_free_kick",
              "under_pressure", "first_time", "n_def_in_triangle", "gk_dist_to_goal"]


# Set D + the new goal-mouth visibility feature (added to shots_lib.py in step 4b)
FEATURES_VIS = FEATURES_D + ["goal_visible_frac"]


def load_shots(path="pooled_shots.csv"):
    """Non-penalty, in-play shots only (penalties/shootouts are handled separately)."""
    shots = pd.read_csv(path)
    shots = shots[(shots["is_penalty"] == 0) & (shots["period"] < 5)].reset_index(drop=True)
    train_df = shots[shots["competition"] != LEVERKUSEN].reset_index(drop=True)
    test_df = shots[shots["competition"] == LEVERKUSEN].reset_index(drop=True)
    return train_df, test_df


def make_model(kind, num_cols, cat_cols=()):
    num_pipe = (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
                if kind == "logistic" else SimpleImputer(strategy="median", add_indicator=True))
    parts = [("num", num_pipe, list(num_cols))]
    if cat_cols:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_cols)))
    pre = ColumnTransformer(parts)
    if kind == "logistic":
        clf = LogisticRegression(C=1.0, max_iter=1000)
    else:
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                             l2_regularization=1.0, random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def score(y, p):
    """Returns (log loss, Brier score, AUC)."""
    return (log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            brier_score_loss(y, p),
            roc_auc_score(y, p))


def load_league(path="league_shots.csv"):
    """Full 2015/16 league seasons (from 06a): non-penalty, in-play shots only."""
    shots = pd.read_csv(path)
    return shots[(shots["is_penalty"] == 0) & (shots["period"] < 5)].reset_index(drop=True)


def logit_clipped(p, eps=1e-6):
    return logit(np.clip(p, eps, 1 - eps))


def calibration_fit(y, p):
    """
    Calibration intercept and slope: regress outcomes on logit(prediction).
    Perfectly calibrated = intercept 0, slope 1.
    Intercept < 0 means predictions are too HIGH overall; > 0 means too LOW (a level problem).
    Slope < 1 means predictions are too extreme; > 1 means too timid (a spread problem).
    """
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(logit_clipped(p).reshape(-1, 1), y)
    return float(lr.intercept_[0]), float(lr.coef_[0][0])