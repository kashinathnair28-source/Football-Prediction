"""
match_simulation.py
--------------------
Part B: Aggregate shot-level xG up to team/match level, then simulate
match outcomes (home win / draw / away win) using a Poisson goal model.

Two goals are scored (pun intended) here:
    1. team_match_xg(): sum predicted shot-xG per team per match.
    2. simulate_match(): given two Poisson goal-rate parameters
       (e.g. team xG-for), simulate the scoreline distribution and
       derive win/draw/loss probabilities.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson


def team_match_xg(shots_with_xg: pd.DataFrame) -> pd.DataFrame:
    """
    shots_with_xg must have columns: id_odsp, event_team, xg
    Returns one row per (match, team) with summed xG.
    """
    agg = (
        shots_with_xg
        .groupby(["id_odsp", "event_team"])["xg"]
        .sum()
        .reset_index()
        .rename(columns={"xg": "team_xg"})
    )
    return agg


def simulate_match(home_xg: float, away_xg: float, max_goals: int = 8) -> dict:
    """
    Build the full scoreline probability matrix assuming home/away
    goals are independent Poisson(home_xg) / Poisson(away_xg), then
    collapse to match outcome probabilities.
    """
    home_probs = poisson.pmf(np.arange(max_goals + 1), home_xg)
    away_probs = poisson.pmf(np.arange(max_goals + 1), away_xg)
    score_matrix = np.outer(home_probs, away_probs)

    p_home_win = np.tril(score_matrix, -1).sum()
    p_draw = np.trace(score_matrix)
    p_away_win = np.triu(score_matrix, 1).sum()

    return {
        "p_home_win": p_home_win,
        "p_draw": p_draw,
        "p_away_win": p_away_win,
        "score_matrix": score_matrix,
    }


def most_likely_scoreline(score_matrix: np.ndarray) -> tuple:
    idx = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)
    return idx  # (home_goals, away_goals)


def evaluate_outcome_predictions(matches: pd.DataFrame) -> dict:
    """
    matches needs columns: p_home_win, p_draw, p_away_win, actual_result
    where actual_result in {'H', 'D', 'A'}.
    Returns accuracy of the argmax-predicted outcome and mean log-loss
    of the true-outcome probability (multiclass log loss).
    """
    outcome_map = {"H": "p_home_win", "D": "p_draw", "A": "p_away_win"}
    preds = matches[["p_home_win", "p_draw", "p_away_win"]].values
    pred_labels = np.array(["H", "D", "A"])[np.argmax(preds, axis=1)]
    accuracy = (pred_labels == matches["actual_result"]).mean()

    true_probs = matches.apply(lambda r: r[outcome_map[r["actual_result"]]], axis=1)
    true_probs = np.clip(true_probs, 1e-6, 1 - 1e-6)
    mean_log_loss = -np.mean(np.log(true_probs))

    return {"accuracy": accuracy, "mean_log_loss": mean_log_loss}
