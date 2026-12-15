"""
shots_lib.py - reusable functions for turning StatsBomb events into a model-ready shots table.
Used by 03a_build_pooled_shots.py. Edit feature logic HERE, then re-run 03a.
"""
import warnings
import numpy as np
import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")

GOAL_X, GOAL_Y = 120.0, 40.0   # centre of the goal (StatsBomb pitch is 120 x 80)
POST_L, POST_R = 36.0, 44.0    # goalposts


def shot_geometry(x, y):
    """Distance to goal centre, and the angle the goal opens to (radians)."""
    dist = np.hypot(GOAL_X - x, GOAL_Y - y)
    a = np.hypot(GOAL_X - x, POST_L - y)
    b = np.hypot(GOAL_X - x, POST_R - y)
    width = POST_R - POST_L
    cos_angle = np.clip((a**2 + b**2 - width**2) / (2 * a * b), -1, 1)
    return dist, np.arccos(cos_angle)


def _side(px, py, ax, ay, bx, by):
    """Which side of the line A->B the point P is on (sign of the result)."""
    return (px - bx) * (ay - by) - (ax - bx) * (py - by)


def freeze_frame_features(frame, shooter_xy):
    """Defenders inside the shooter->posts triangle, and goalkeeper distance to goal."""
    if not isinstance(frame, list):
        return pd.Series({"n_def_in_triangle": np.nan, "gk_dist_to_goal": np.nan})
    sx, sy = shooter_xy
    n_def, gk_dist = 0, np.nan
    for p in frame:
        if p["teammate"]:
            continue
        px, py = p["location"]
        if p["position"]["name"] == "Goalkeeper":
            gk_dist = np.hypot(GOAL_X - px, GOAL_Y - py)
            continue
        d1 = _side(px, py, sx, sy, GOAL_X, POST_L)
        d2 = _side(px, py, GOAL_X, POST_L, GOAL_X, POST_R)
        d3 = _side(px, py, GOAL_X, POST_R, sx, sy)
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        if not (has_neg and has_pos):      # same side of all three edges = inside
            n_def += 1
    return pd.Series({"n_def_in_triangle": n_def, "gk_dist_to_goal": gk_dist})


def goal_visibility(frame, shooter_xy, radius=0.5):
    """
    Share of the goal mouth (0-1) NOT blocked by opponents, as seen from the shooter.
    Each opponent (keeper included) is treated as a circle of `radius` yards; we work out the
    angular 'shadow' it casts from the shooter's position, clip it to the goal mouth, merge
    overlapping shadows, and return 1 - blocked/total. NaN when there is no freeze frame.
    Assumptions: opponents only (teammates ignored), players are circles, camera-visible players only.
    """
    if not isinstance(frame, list):
        return np.nan
    sx, sy = shooter_xy
    th_a = np.arctan2(POST_L - sy, GOAL_X - sx) #Calculating the angle, similar to last time- angle between post and shooters
    th_b = np.arctan2(POST_R - sy, GOAL_X - sx)
    lo, hi = min(th_a, th_b), max(th_a, th_b) #Calculating the angle for measuring width of the goalmouth visible to the shooter. lo= smaller angle, hi= the larger angle
    total = hi - lo #width of the goalmouth visible
    if total <= 0:
        return np.nan
    shadows = []
    #Ignoring 2 cases- Own teammate, and all those players who are either in line with the shooter (cannot block) or behind the shooter
    for p in frame:
        if p["teammate"]:
            continue
        px, py = p["location"]
        if px <= sx:                      # behind the shooter: cannot block
            continue
        d = np.hypot(px - sx, py - sy) #Now, calculating the width of the blocker and the distance to the shooter- how much of the goalmouth is the blocker covering
        centre = np.arctan2(py - sy, px - sx)
        half = np.arcsin(min(radius / d, 1.0)) #half width of the defender/blocker. Everything assumes tht the defender is a circle of 0.5 yards. As the distance gets closer, they look bigger to the shooter
        a, b = max(centre - half, lo), min(centre + half, hi) #Both the halves of the defdners body- cnetre-half and centre+half. Smaller angle of the defender always paired with the smaller angle of the goal 
        if b > a:  #b>a- blocking defenders exist- because b= larger part of the shooters goalmouth vision
            shadows.append((a, b))
    blocked, cur_end = 0.0, -np.inf
    for a, b in sorted(shadows):          # merge overlapping shadows
        if a > cur_end: #if there is an entirely new defender blocking along with another defender- we add both their shadow values
            blocked += b - a
            cur_end = b
        elif b > cur_end: #if the second defender occupies a part of the first defender's area, then the diff between the 2 would be the width
            blocked += b - cur_end
            cur_end = b
    return float(np.clip(1 - blocked / total, 0, 1))


def extract_shots(competition_id, season_id, label):
    """Download every match of a competition-season and return one row per shot."""
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    frames = []
    for _, m in matches.iterrows():
        ev = sb.events(match_id=m["match_id"])
        s = ev[ev["type"] == "Shot"].copy()
        s["match_id"] = m["match_id"]
        s["match_date"] = m["match_date"]
        s["home_team"] = m["home_team"]
        s["away_team"] = m["away_team"]
        frames.append(s)
    shots = pd.concat(frames, ignore_index=True)
    shots["competition"] = label

    shots["x"] = shots["location"].apply(lambda l: l[0])
    shots["y"] = shots["location"].apply(lambda l: l[1])
    geo = [shot_geometry(x, y) for x, y in zip(shots.x, shots.y)]
    shots["distance"] = [g[0] for g in geo]
    shots["angle"] = [g[1] for g in geo]

    ff = shots.apply(lambda r: freeze_frame_features(r.get("shot_freeze_frame"), (r.x, r.y)), axis=1)
    shots = pd.concat([shots, ff], axis=1)
    shots["goal_visible_frac"] = [goal_visibility(f, (x, y))
                                  for f, x, y in zip(shots["shot_freeze_frame"], shots.x, shots.y)]
    # a keeper this far from goal is almost certainly a data quirk -> treat as missing
    shots.loc[shots["gk_dist_to_goal"] > 40, "gk_dist_to_goal"] = np.nan

    shots["is_goal"] = (shots["shot_outcome"] == "Goal").astype(int)
    shots["is_penalty"] = (shots["shot_type"] == "Penalty").astype(int)
    shots["is_free_kick"] = (shots["shot_type"] == "Free Kick").astype(int)
    shots["is_header"] = (shots["shot_body_part"] == "Head").astype(int)
    shots["under_pressure"] = shots["under_pressure"].fillna(False).astype(int)
    shots["first_time"] = shots["shot_first_time"].fillna(False).astype(int)

    keep = [
        "competition", "match_id", "match_date", "home_team", "away_team",
        "team", "player", "minute", "second", "period", "play_pattern",
        "x", "y", "distance", "angle", "n_def_in_triangle", "gk_dist_to_goal", "goal_visible_frac",
        "shot_body_part", "shot_type", "shot_technique", "under_pressure", "first_time",
        "is_header", "is_free_kick", "is_penalty", "shot_outcome", "is_goal",
        "shot_statsbomb_xg",   # benchmark only, never a model input
    ]
    return shots[keep]