"""
data_loader.py
---------------
Utilities to load and lightly clean the Kaggle "Football Events" dataset
(secareanualin/football-events).

Expected files (place raw downloads in ../data/raw/):
    events.csv
    ginf.csv
    dictionary.txt   (optional, for reference only)

Download:
    kaggle datasets download -d secareanualin/football-events -p data/raw --unzip
    (or download manually from kaggle.com and unzip into data/raw/)
"""

import os
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def load_events(raw_dir: str = RAW_DIR) -> pd.DataFrame:
    """Load the raw event-level data."""
    path = os.path.join(raw_dir, "events.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Download the dataset from Kaggle "
            "(secareanualin/football-events) and place events.csv in data/raw/."
        )
    df = pd.read_csv(path, low_memory=False)
    return df


def load_game_info(raw_dir: str = RAW_DIR) -> pd.DataFrame:
    """Load match-level metadata (teams, odds, final score, league, date)."""
    path = os.path.join(raw_dir, "ginf.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Download the dataset from Kaggle "
            "(secareanualin/football-events) and place ginf.csv in data/raw/."
        )
    df = pd.read_csv(path)
    return df


def build_shots_dataframe(events: pd.DataFrame) -> pd.DataFrame:
    """
    Filter the raw events table down to shot events and rename/clean
    the columns we need for xG modelling.

    Key raw columns used (per the dataset dictionary):
        event_type      1 = Corner, ... shots are usually event_type == 1 (attempt)
        is_goal          1 if the shot resulted in a goal
        location         encoded shot location zone (1-19)
        bodypart         1 = right foot, 2 = left foot, 3 = head
        assist_method    0 = none, 1 = pass, 2 = cross, 3 = header pass, 4 = through ball
        situation        1 = open play, 2 = set piece, 3 = corner, 4 = free kick
        shot_place       encoded target zone within the goal (only known post-shot,
                          so this is EXCLUDED from the xG feature set to avoid leakage)
    """
    shots = events[events["event_type"] == 1].copy()

    keep_cols = [
        "id_odsp", "time", "side", "event_team", "opponent",
        "player", "location", "bodypart", "assist_method",
        "situation", "is_goal",
    ]
    shots = shots[[c for c in keep_cols if c in shots.columns]].dropna(
        subset=["location", "bodypart", "situation"]
    )
    shots["is_goal"] = shots["is_goal"].astype(int)
    return shots.reset_index(drop=True)
