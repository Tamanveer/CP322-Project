# AI use: written with generative AI assistance (Claude).
"""Demo: predict NBA home-team wins with the final saved model.

Run `nba_home_win_prediction.ipynb` once first. It creates the two files this script needs:
    results/final_model.joblib       the tuned final model + its feature list
    data/nba_games_processed.csv     one row of pre-game features per game

Examples
    python predict_game.py                          # 5 random test-set games
    python predict_game.py --random 10 --seed 3     # 10 different random test-set games
    python predict_game.py --game-id 22200477       # one specific game
    python predict_game.py --team "Boston Celtics" --season 2022
    python predict_game.py --date 2022-12-21        # every game on one day

Only test-set games (played after the training cutoff) are offered by default,
so the model has never seen any of the games it predicts. Use --any to allow all games.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Paths are relative to this script's folder, so the demo works from any working directory.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "results" / "final_model.joblib"
DATA_PATH = PROJECT_DIR / "data" / "nba_games_processed.csv"
ELO_HOME_ADV = 100   # must match ELO_HOME_ADV in the notebook (used only for the Elo-only comparison column)


def load():
    try:
        bundle = joblib.load(MODEL_PATH)
        games = pd.read_csv(DATA_PATH, parse_dates=["GAME_DATE_EST"])
    except FileNotFoundError as e:
        sys.exit(f"{e.filename} not found - run nba_home_win_prediction.ipynb first.")
    return bundle, games


def select(games, args, test_start):
    pool = games if args.any else games[games.GAME_DATE_EST >= test_start]
    if args.game_id is not None:
        rows = games[games.GAME_ID == args.game_id]
    elif args.date:
        rows = pool[pool.GAME_DATE_EST == pd.Timestamp(args.date)]
    elif args.team:
        rows = pool[(pool.HOME_TEAM == args.team) | (pool.VISITOR_TEAM == args.team)]
        if args.season:
            rows = rows[rows.SEASON == args.season]
        rows = rows.tail(args.random)
    else:
        rows = pool.sample(min(args.random, len(pool)), random_state=args.seed)
    if rows.empty:
        sys.exit("No matching games. Team names look like 'Boston Celtics'; test-set dates run from " + str(test_start.date()))
    return rows.sort_values("GAME_DATE_EST")


def predict(bundle, rows):
    p_home = bundle["model"].predict_proba(rows[bundle["features"]])[:, 1]
    p_elo = 1 / (1 + 10 ** (-(rows.ELO_diff + ELO_HOME_ADV) / 400))
    out = pd.DataFrame({
        "date": rows.GAME_DATE_EST.dt.strftime("%Y-%m-%d"),
        "matchup": rows.VISITOR_TEAM + " @ " + rows.HOME_TEAM,
        "P(home win)": p_home.round(3),
        "Elo-only P": p_elo.round(3).to_numpy(),
        "predicted": np.where(p_home >= 0.5, rows.HOME_TEAM, rows.VISITOR_TEAM),
        "actual": np.where(rows.HOME_TEAM_WINS == 1, rows.HOME_TEAM, rows.VISITOR_TEAM),
    })
    out["correct"] = np.where(out.predicted == out.actual, "yes", "no")
    return out


def explain(bundle, row):
    """Key pre-game inputs for a single game, so the audience can see why the model leans one way."""
    keys = ["ELO_home", "ELO_away", "NET_RTG_r10_home", "NET_RTG_r10_away", "WIN_r10_home", "WIN_r10_away",
            "BACK_TO_BACK_home", "BACK_TO_BACK_away", "STREAK_home", "STREAK_away"]
    r = row.iloc[0]
    print("\nPre-game inputs (computed only from earlier games):")
    for k in keys:
        print(f"  {k:20s} {r[k]:8.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-id", type=int)
    ap.add_argument("--team")
    ap.add_argument("--season", type=int, help="season start year, e.g. 2021 for 2021-22 (use with --team)")
    ap.add_argument("--date", help="YYYY-MM-DD")
    ap.add_argument("--random", type=int, default=5, help="number of games to show (default 5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--any", action="store_true", help="allow training-period games too")
    args = ap.parse_args()

    bundle, games = load()
    test_start = pd.Timestamp(bundle["test_start"])
    rows = select(games, args, test_start)
    out = predict(bundle, rows)

    print(f"Model: {bundle['name']}  ({len(bundle['features'])} pre-game features, trained on games before {test_start.date()})\n")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(out.to_string(index=False))
    if len(out) > 1:
        print(f"\nCorrect: {(out.correct == 'yes').sum()} of {len(out)}")
    else:
        explain(bundle, rows)


if __name__ == "__main__":
    main()
