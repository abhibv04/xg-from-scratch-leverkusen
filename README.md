# xg-from-scratch-leverkusen
An xG model, built from scratch, evaluated against an industry standard xG model How does it compare?

A step-by-step build of an expected goals model on StatsBomb open data, tested on a season everyone has an opinion about, and a look at which conclusions depend on the model you use.

I built an expected goals (xG) model from scratch on [StatsBomb open data](https://github.com/statsbomb/open-data), tested it on Bayer Leverkusen's unbeaten 2023/24 Bundesliga season, and asked a question beyond "was it a fluke?":

**Which conclusions about the season survive a change of xG model, and which depend on the model you pick?**

<img width="2400" height="1200" alt="04_robust_vs_fragile" src="https://github.com/user-attachments/assets/dc705c23-116d-45e3-b15c-9b72c3c4e758" />


## Headline results

<img width="509" height="286" alt="image" src="https://github.com/user-attachments/assets/a7d9a5a3-9ace-4e07-97c7-8b1857a68445" />


Leverkusen actually finished with 28 wins, 6 draws, 0 losses and 90 points.

- **Robust across all three models:** the chances were worth roughly 72 to 75 points, and an unbeaten season from the chances alone was a 1-in-300 to 1-in-1,000 event. Their defence conceded about what was expected.
- **Fragile, depends on the model:** how much of their finishing was luck. The gap runs from 2.9 to 1.7 standard deviations of luck depending on the model.
- **Where the first model went wrong:** trained on tournaments, it was about 12% below StatsBomb's xG on Leverkusen's shots. That is mainly a *level* problem, and a cheap recalibration learned from other leagues repairs part of it.
- **League data versus more data:** at equal training size (7.5k shots), league and tournament data barely differ. The gain in ranking quality came from volume, which lets a flexible model use the data. The learning curve had not flattened at 37k shots.
- On 908 test shots, my final model and StatsBomb's could not be told apart statistically (match-level bootstrap intervals include zero). That does not prove they are equal.

## How the model works

Nine inputs per shot, in three families. No weights are set by hand: the model learns them from the data.

| Family | Feature | What it is |
|---|---|---|
| Geometry | `distance` | Distance from the shot to the centre of the goal |
| Geometry | `angle` | The angle the goal mouth opens to, between the two posts |
| Shot context | `is_header` | Taken with the head |
| Shot context | `is_free_kick` | Direct free kick (penalties are excluded from the model) |
| Shot context | `under_pressure` | Shooter was being pressured |
| Shot context | `first_time` | Struck without controlling the ball first |
| Freeze frame | `gk_dist_to_goal` | How far the goalkeeper stands from the centre of the goal |
| Freeze frame | `n_def_in_triangle` | Opponents between the shooter and the two posts |
| Freeze frame | `goal_visible_frac` | **Engineered feature:** share of the goal mouth not blocked by any opponent |

`goal_visible_frac` treats each opponent as a circle, computes the angular shadow it casts on the goal mouth from the shooter's position, merges overlapping shadows, and returns the visible share. See `shots_lib.py` (`goal_visibility`).

Deliberately **not** used as inputs: the shot outcome (it is the answer), the player's name, and StatsBomb's own xG (used only as a benchmark).

![What the model looks at](charts/02_feature_importance.png)

## Design decisions that matter

- **Leverkusen is a hold-out.** It is never used to train a model or to choose one. Each stage scores it once.
- **Cross-validation is grouped by match**, so shots from one match never sit on both sides of a split.
- **Selection rule, written in code:** pick the simplest model whose cross-validated log loss is within 0.002 of the best.
- **Leave-one-league-out validation** for the league models: train on three leagues, test on the fourth.
- **Two models only, by choice:** logistic regression (the standard interpretable baseline) and gradient boosting (the standard flexible model for tabular data). A side check of a random forest and a small neural network found nothing distinguishable from boosting on Leverkusen, so no further candidates were added after seeing test results.
- **Level shifts are fitted on other leagues' goals, never on Leverkusen's.** A shift fitted on Leverkusen's own matches forces xG to equal goals and cannot measure over-performance. Script `04` keeps one such version (regime d) as a labelled diagnostic only.

## Repository contents

| File | Purpose |
|---|---|
| `shots_lib.py` | Turns StatsBomb events into a shots table with all features |
| `model_utils.py` | Model pipelines, metrics, calibration helpers, data loaders |
| `03a_build_pooled_shots.py` | Downloads tournaments and Leverkusen 2023/24 shots |
| `06a_build_league_shots.py` | Downloads four full 2015/16 league seasons (Premier League, La Liga, Serie A, Ligue 1) |
| `04_final_model_and_domain_shift.py` | Diagnosis: how the tournament model behaves on Leverkusen |
| `06b_league_fix.py` | Seven training setups, selected by league cross-validation, then the hold-out |
| `07_domain_vs_volume.py` | Control experiment: league data, or just more data? Also writes `learning_curve.csv`, which `08` reads for chart 03 |
| `05_season_analysis.py` | Match-level win/draw/loss probabilities, expected points, unbeaten probability |
| `08_make_charts.py` | Builds every chart in `charts/` |
| `run_pipeline.py` | Runs the steps above in order, with timing |
| `side_checks/` | Random forest and neural-network comparison, and the bootstrap noise check behind the footnote on model choice |
| `learning/` | Early steps kept for reference: `01_build_shots_table.py`, `02_baseline_xg.py`, `03b_feature_experiments.py` |
| `results/` | Snapshot of the result tables from my run |
| `charts/` | Charts used in the write-up |

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py            # core path
python run_pipeline.py --full     # also runs the diagnosis (04) and the control experiment (07)
python run_pipeline.py --dry-run  # print the plan only
```

Or run the steps yourself, in this order:

1. `03a_build_pooled_shots.py`  → `pooled_shots.csv`
2. `06a_build_league_shots.py`  → `league_shots.csv`
3. `04_final_model_and_domain_shift.py` (optional diagnosis)
4. `06b_league_fix.py`  → `league_cv_results.csv`, `leverkusen_holdout_results.csv`, `leverkusen_xg_v2.csv`
5. `07_domain_vs_volume.py` (optional control)
6. `05_season_analysis.py`  → `leverkusen_match_xg.csv`
7. `08_make_charts.py`  → `charts/`

The two download steps (3a, 6a) take several minutes on the first run and are cached afterwards. If you change `shots_lib.py`, delete `shots_cache/`, `league_cache/` and the two CSVs, then re-run from step 1, otherwise old cached files will be reused without the new column. Step 05 needs an internet connection to read match scores. Chart 03 (the learning curve) is only built if step 07 has been run; otherwise `08` skips it with a note.

## Data and attribution

Data: [StatsBomb open data](https://github.com/statsbomb/open-data). StatsBomb's terms ask for attribution when you publish work based on their data, so please read the licence in their repository and credit them. This repo does not include the raw or derived shot tables (see `.gitignore`); the scripts rebuild them.

## Limitations

- One team, one season. xG measures chances, not ability, so this cannot separate skill from luck.
- Training leagues are 2015/16 and the test season is 2023/24, so a league shift and an era shift are mixed together.
- Shots and matches are treated as independent; game state (for example, defending a lead) is ignored.
- Boosting settings were not retuned for each training size.
- Goal-mouth visibility is two-dimensional, ignores teammates who block shots, and only sees players the camera saw.

## Roadmap

- Pre-shot context features (cutbacks, through balls, crosses, dribbles).
- Per-size tuning of the flexible model.
- More teams and seasons.
- Player finishing skill with shrinkage.
- An expected threat (xT) model built on the final xG.

## Author

[Your name] · MSc Data Analytics in Football · [LinkedIn] · [Email]
