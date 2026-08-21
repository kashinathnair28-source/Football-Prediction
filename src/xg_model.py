"""
xg_model.py
-----------
Part A: Build an Expected Goals (xG) model from shot-level event data.

Approach:
    1. Map the dataset's encoded `location` zone to an approximate
       (distance, angle) to goal, since exact x/y coordinates aren't
       provided in this dataset (unlike StatsBomb).
    2. Fit a baseline logistic regression (interpretable).
    3. Fit a gradient-boosted tree model (XGBoost) for comparison.
    4. Evaluate both with log-loss, ROC-AUC, and a calibration curve.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Approximate (distance_to_goal_yards, angle_degrees) midpoints per
# location zone code, based on the dataset dictionary's verbal
# descriptions (zone 1 = "attacking half", ... zone 19 = "left side
# of the box", etc). These are coarse, hand-calibrated estimates —
# documented here so they're easy to refine.
LOCATION_TO_DISTANCE_ANGLE = {
    1: (40, 0), 2: (35, 0), 3: (25, 25), 4: (25, -25), 5: (18, 0),
    6: (12, 20), 7: (12, -20), 8: (8, 0), 9: (6, 15), 10: (6, -15),
    11: (30, 35), 12: (30, -35), 13: (16, 0), 14: (10, 0), 15: (20, 0),
    16: (14, 30), 17: (14, -30), 18: (4, 0), 19: (16, 40),
}


def add_geometry_features(shots: pd.DataFrame) -> pd.DataFrame:
    shots = shots.copy()
    dist_angle = shots["location"].map(LOCATION_TO_DISTANCE_ANGLE)
    shots["distance"] = dist_angle.apply(lambda t: t[0] if isinstance(t, tuple) else np.nan)
    shots["angle"] = dist_angle.apply(lambda t: abs(t[1]) if isinstance(t, tuple) else np.nan)
    shots = shots.dropna(subset=["distance", "angle"])
    return shots


def build_feature_pipeline():
    categorical = ["bodypart", "situation", "assist_method"]
    numeric = ["distance", "angle"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric),
    ])
    return pre, categorical + numeric


def train_logistic_xg(shots: pd.DataFrame, test_size=0.2, random_state=42):
    shots = add_geometry_features(shots)
    pre, feature_cols = build_feature_pipeline()

    X = shots[feature_cols]
    y = shots["is_goal"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "log_loss": log_loss(y_test, preds),
        "roc_auc": roc_auc_score(y_test, preds),
        "brier": brier_score_loss(y_test, preds),
    }
    return pipe, (X_test, y_test, preds), metrics


def train_xgboost_xg(shots: pd.DataFrame, test_size=0.2, random_state=42):
    from xgboost import XGBClassifier

    shots = add_geometry_features(shots)
    pre, feature_cols = build_feature_pipeline()

    X = shots[feature_cols]
    y = shots["is_goal"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = Pipeline([
        ("pre", pre),
        ("clf", XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            eval_metric="logloss", random_state=random_state,
        )),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "log_loss": log_loss(y_test, preds),
        "roc_auc": roc_auc_score(y_test, preds),
        "brier": brier_score_loss(y_test, preds),
    }
    return pipe, (X_test, y_test, preds), metrics


def get_calibration_curve(y_test, preds, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_test, preds, n_bins=n_bins, strategy="quantile")
    return prob_true, prob_pred
