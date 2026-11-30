# Report outline: where each result goes

A working map for writing the report. It lists which numbers, tables and figures from the notebook belong in each required section, and which proposal-feedback items each section has to close. The team writes the prose. This file is not part of the submission ZIP.

All numbers below come from the committed run of `nba_home_win_prediction.ipynb` (test set = 4,634 games, 2018-12-17 to 2022-12-22).

---

## Title page
Project title, **Group ID**, every member's **full name and student ID**. *(Feedback: these were missing from the proposal.)*

## Abstract (~150 words)
Problem → data (23,161 games, 50 lagged features) → models (LR / RF / GBM vs Always-home and Elo baselines, time-series CV) → headline result (≈64.7% accuracy and 0.633 log loss, vs 56.0% / 0.689) → main finding (Elo difference dominates; the models are statistically tied; home-advantage drift hurts test performance).

## 1. Introduction
* Task: binary classification of `HOME_TEAM_WINS`, using pre-game information only. Positive class = home win.
* Why it matters: win probabilities for forecasting, scheduling and fatigue analysis, and betting-market efficiency. Also why log loss matters more than accuracy here.
* Overview of the approach and the structure of the report.

## 2. Background and related work
* **Background (focused):**
  * Elo with a margin-of-victory multiplier
  * L1/L2 logistic regression
  * random forest (bagging + feature subsampling)
  * histogram gradient boosting
  * metrics: log loss, Brier score, ROC-AUC, accuracy/precision/recall/F1
  * TimeSeriesSplit
  * McNemar's test and the paired bootstrap
* **Related work:** 2–4 papers, ideally 2024–26, on NBA/sports outcome prediction. For each, state how ours differs. Likely differences:
  * we use a strict chronological evaluation; many public notebooks use random splits and/or same-game box scores;
  * we include a calibration and significance analysis;
  * we analyse home-advantage drift.

## 3. Methodology
### 3.1 Data and preprocessing *(feedback: give the tables used and the column counts)*
* Kaggle *NBA games data* (Lauga). Uses `games.csv` (26,651 × 21) and `teams.csv` (30 × 14). The other 3 tables are not used.
* Cleaning funnel (notebook §3, §8):
  * 26,651 raw rows
  * → 23,273 after keeping the regular season only
  * → 23,244 after removing 29 duplicates
  * → 23,161 after the warm-up filter (83 games where a team had fewer than 5 prior games)
* 99 missing box scores, all in 2003 preseason games, so they are removed by the regular-season filter. 0 missing values remain.
* Split:
  * chronological 80/20 at a date boundary: train 18,527 games (2003-11-07 to 2018-12-16), test 4,634 games;
  * 5-fold `TimeSeriesSplit` inside the training rows for tuning;
  * scaler inside a `Pipeline`. *(Feedback: validation inside the training split.)*

### 3.2 Feature engineering *(feedback: say "new columns", and show no box-score leakage)*
50 features in 5 groups:

| Group | Columns |
|---|---|
| Elo | 3 |
| Rolling/form | 39 |
| Streak | 3 |
| Venue | 3 |
| H2H | 2 |

* **Elo:** start 1500, K = 20, home advantage 100, 538-style margin-of-victory multiplier, 75% carry-over between seasons.
* **Rolling/form:** `shift(1)` rolling 10-game means of PTS, FG%, FT%, 3P%, AST, REB, points allowed, win rate and net rating. Also rest days (capped at 7), back-to-back flag, season win% and games played. Each comes in home/away/diff form.
* **Streak:** signed win/loss streak going into the game.
* **Venue:** home team's home win% and visitor's road win% this season. *(Proposal promise: "how teams play home vs away".)*
* **H2H:** home team's win rate over the last 5 meetings, and the number of meetings.
* **Leakage evidence (§8 output):**
  * corr(result, Elo change *into* the game) = 0.016 vs 0.761 *after* the game; for WIN_r10, 0.006 vs 0.678;
  * same-game point difference correlates 0.80 with the result vs 0.16 for its pre-game rolling average, and same-game PTS "predicts" 100% of games. That is why box scores are excluded.
* **Original contribution beyond public Kaggle notebooks** *(feedback):*
  * Elo rebuilt from scratch
  * strictly lagged features with an explicit leakage test
  * time-series CV
  * significance testing
  * calibration analysis
  * feature-group ablation
  * season-level drift analysis

### 3.3 Models and hyperparameters
`results/best_params.csv`, `results/cv_*.csv`:

| Model | Search | Chosen setting |
|---|---|---|
| LR (`saga`) | grid: C ∈ 10^[-3, 1] (9 values) × {L1, L2} | C = 0.032, L1 |
| RF | random search, 20 of: n_estimators {300, 500}, max_depth {4, 6, 8, 12, None}, min_samples_leaf {50…800}, max_features {sqrt, 0.3, 0.5, 0.7} | 300 trees, depth 4, leaf 50, max_features 0.7 |
| HistGBM | random search, 30 of: lr {0.01…0.1}, max_iter {100…800}, depth {2…6, None}, leaf {20…200}, L2 {0…30} | lr 0.01, 400 iterations, depth 3, leaf 100, L2 = 1 |

Also report the untuned RF/GBM settings (§13) and both baselines.

### 3.4 Individual contributions
A table with one row per member (required by the rubric).

### 3.5 Validation and metrics
* Selection criterion = CV log loss.
* Test metrics: accuracy, precision, recall, F1, ROC-AUC, log loss, Brier score.
* Significance: 1,000-resample paired bootstrap + exact McNemar's test.

## 4. Results and analysis (25 pts, the most important section)
**Tables:** `model_comparison.csv`, `significance.csv`, `ablation.csv`, `by_season.csv`.
**Figures:**
* `eda_home_win_rate.png`
* `tuning_*.png`
* `roc.png`
* `calibration.png`
* `confusion_matrices.png`
* `ablation.png`
* `importance.png`
* `home_advantage_by_season.png`

Points to *interpret*, not just report:
1. **All learned models beat both baselines, but only modestly beat Elo.**
   * Tuned LR vs Always-home: +8.8 accuracy points, −0.056 log loss (both significant).
   * vs the Elo formula: −0.014 log loss (95% CI −0.018 to −0.010, significant), but the +0.5-point accuracy gain is **not** significant (McNemar p = 0.13).
   * Lesson: log loss separates the models where accuracy can't.
2. **LR = RF = GBM.**
   * Test log loss: 0.633 / 0.634 / 0.633. CV log loss: 0.5995 / 0.6019 / 0.6019. All pairwise CIs include 0.
   * Interpretation: the signal is close to linear in Elo difference plus a few adjustments, and single games are very noisy (even the best model is wrong on about 35% of them). Trees gain nothing from interactions and must be heavily regularized (depth 3–4, large leaves).
   * LR is chosen because it has the lowest CV log loss and is the simplest and most interpretable.
3. **What carries the signal** (permutation importance, coefficients):
   * ELO_diff dominates (coefficient 0.63 per SD);
   * then NET_RTG_r10_diff (0.14) and BACK_TO_BACK_diff (−0.10: fatigue matters);
   * L1 zeroes 26 of the 50 features, because home/away/diff versions are redundant.
4. **Ablation:**
   * Elo alone (3 features) is almost as good as everything: CV 0.6015 vs 0.5995.
   * Rolling/form alone is clearly worse (0.6126).
   * Streak and H2H add about 0, because they are already summarized by Elo and rolling form.
   * Venue adds a small, consistent gain for both models (GBM CV 0.6022 → 0.6018).
5. **Why test is worse than CV (0.633 vs 0.600): distribution shift.**
   * Home win rate was 0.595 in training. In the test seasons it was 0.551 (2019-20), 0.544 (2020-21, COVID: few or no fans) and 0.544 (2021-22), then back to 0.610 in 2022-23.
   * The model keeps predicting about 0.59–0.60 every season, so it over-predicts home wins exactly when home advantage vanished.
   * Log loss is worst in 2020-21 (0.648) and best in 2018-19 (0.597).
6. **Error pattern:**
   * The models predict a home win about 69% of the time vs 56% actual, so most errors are home losses predicted as wins (confusion-matrix top-right).
   * Recall is high (0.80) and precision is about 0.65.
7. **Calibration** (`calibration.png`):
   * Above a predicted 0.5, every curve sits slightly below the diagonal. For example, a predicted 0.75 → about 0.71 actual for LR/GBM and about 0.67 for Elo. So the models over-predict home wins in the test era, which ties back to point 5.
   * LR and GBM are better calibrated than the raw Elo formula, which explains their log-loss gain without an accuracy gain.
   * The lowest bins (below 0.2) contain very few games, so ignore their wiggles.

## 5. Conclusions
* Summary.
* Limitations:
  * no player-level information (injuries, rest days for stars, trades);
  * no betting lines;
  * home advantage treated as constant;
  * only one test period;
  * the Elo parameters were fixed rather than tuned.
* Future work:
  * a time-varying home-advantage feature, or rolling-window retraining / recalibration;
  * player availability from `games_details.csv`;
  * comparing against betting-market probabilities.

## 6. References (APA)
Kaggle dataset; scikit-learn; FiveThirtyEight Elo methodology; the 2–4 related-work papers; McNemar (1947) / Dietterich (1998) for the significance testing.
