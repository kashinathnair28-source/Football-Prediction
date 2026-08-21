# Expected Goals (xG) Model & Match Outcome Prediction

A football analytics project: build an Expected Goals (xG) model from shot-level
event data, aggregate it to team/match level, and predict match outcomes
(Home Win / Draw / Away Win) — with an optional Bayesian hierarchical model of
team attack/defense strength.

## Why this project

Most public football stats stop at aggregated counts (shots, goals, cards), which
can be misleading — a team taking 10 long-range shots looks the same as a team
taking 10 shots inside the six-yard box under simple counting. xG weights each
shot by its actual probability of becoming a goal, given its context.

This project builds that model from scratch, then uses it for something concrete:
simulating match outcomes and comparing predicted results to what actually happened.

## Project structure

```
football-xg-project/
├── data/
│   └── raw/              # place downloaded Kaggle CSVs here (not committed)
├── notebooks/
│   └── xg_analysis.ipynb # main analysis notebook (Parts A, B, C)
├── src/
│   ├── data_loader.py         # load & clean raw event data
│   ├── xg_model.py            # Part A: logistic regression + XGBoost xG models
│   ├── match_simulation.py    # Part B: Poisson match outcome simulation
│   └── bayesian_team_strength.py  # Part C: Bayesian hierarchical team strength
├── reports/
│   └── figures/           # saved plots (calibration curves, etc.)
├── requirements.txt
└── README.md
```

## Dataset

[Football Events](https://www.kaggle.com/datasets/secareanualin/football-events)
(Kaggle, `secareanualin/football-events`): 941K+ events across 9,074 matches from
the top 5 European leagues (England, Spain, Germany, Italy, France),
2011/12–2016/17. Includes event type, shot location zone, body part, assist
method, situation, and match-level metadata with betting odds (`ginf.csv`).

**Setup:**
1. Download the dataset from Kaggle (requires a free Kaggle account):
   - Via the Kaggle API: `kaggle datasets download -d secareanualin/football-events -p data/raw --unzip`
   - Or manually download and unzip into `data/raw/`
2. Confirm `data/raw/events.csv` and `data/raw/ginf.csv` exist.
3. Run the notebook.

## Methodology

**Part A — xG model**
- Features: shot distance & angle (derived from the dataset's encoded location
  zone), body part, situation, assist method.
- Models: logistic regression (interpretable baseline) vs. XGBoost (comparison).
- Evaluation: log-loss, ROC-AUC, Brier score, and a calibration curve (predicted
  probability vs. observed goal rate) — calibration matters more than raw accuracy
  for a probabilistic model like xG.

**Part B — Match outcome simulation**
- Sum shot-xG per team per match.
- Treat each team's match xG as a Poisson goal-rate parameter; build the full
  scoreline probability matrix and collapse to Home/Draw/Away probabilities.
- Evaluate against actual results (accuracy of the most-likely outcome, and
  log-loss of the true-outcome probability).

**Part C — Bayesian team strength (optional)**
- Hierarchical Bayesian model (Dixon–Coles / Karlis–Ntzoufras style) estimating
  each team's attack/defense strength with partial pooling, plus a home-advantage
  parameter. Requires `pymc`.

## Limitations

- Shot `location` is an encoded zone, not exact coordinates — distance/angle are
  hand-calibrated approximations, documented in `src/xg_model.py`.
- The Poisson outcome model assumes independent home/away goals, which slightly
  understates draw probability (Dixon & Coles' original paper corrects for this
  with a low-score dependence term — a natural next step).
- No player-level or in-game-state (score, red cards) features yet.

## Requirements

See `requirements.txt`. Core: `pandas`, `numpy`, `scikit-learn`, `xgboost`,
`scipy`, `matplotlib`. Optional (Part C): `pymc`.

## Author

Kashinath — Statistics student, Symbiosis Statistical Institute, Pune.
