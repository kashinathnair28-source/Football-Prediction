"""
bayesian_team_strength.py
--------------------------
Part C (optional, showcases Bayesian Inference coursework): a
hierarchical Bayesian model of team attack/defense strength, in the
spirit of Dixon & Coles (1997) / Karlis & Ntzoufras (2003).

Model:
    goals_home ~ Poisson(exp(home_adv + attack[home_team] - defense[away_team]))
    goals_away ~ Poisson(exp(attack[away_team] - defense[home_team]))

    attack[t], defense[t] ~ Normal(0, sigma), sigma ~ HalfNormal
    home_adv ~ Normal(0, 1)

Requires PyMC (pip install pymc). Kept separate from the core sklearn
pipeline so Parts A/B run without a PyMC install.
"""

import numpy as np
import pandas as pd


def fit_dixon_coles_bayesian(matches: pd.DataFrame, draws=1000, tune=1000, chains=2):
    """
    matches needs columns: home_team, away_team, home_goals, away_goals
    Returns the fitted PyMC model, trace (InferenceData), and a
    team-strength summary DataFrame.
    """
    import pymc as pm

    teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    home_idx = matches["home_team"].map(team_idx).values
    away_idx = matches["away_team"].map(team_idx).values
    home_goals = matches["home_goals"].values
    away_goals = matches["away_goals"].values

    with pm.Model() as model:
        sigma_attack = pm.HalfNormal("sigma_attack", sigma=1.0)
        sigma_defense = pm.HalfNormal("sigma_defense", sigma=1.0)

        attack_raw = pm.Normal("attack_raw", mu=0, sigma=sigma_attack, shape=n_teams)
        defense_raw = pm.Normal("defense_raw", mu=0, sigma=sigma_defense, shape=n_teams)

        # sum-to-zero constraint for identifiability
        attack = pm.Deterministic("attack", attack_raw - attack_raw.mean())
        defense = pm.Deterministic("defense", defense_raw - defense_raw.mean())

        home_adv = pm.Normal("home_adv", mu=0.2, sigma=0.5)

        home_rate = pm.math.exp(home_adv + attack[home_idx] - defense[away_idx])
        away_rate = pm.math.exp(attack[away_idx] - defense[home_idx])

        pm.Poisson("home_goals_obs", mu=home_rate, observed=home_goals)
        pm.Poisson("away_goals_obs", mu=away_rate, observed=away_goals)

        trace = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=0.9)

    attack_mean = trace.posterior["attack"].mean(dim=("chain", "draw")).values
    defense_mean = trace.posterior["defense"].mean(dim=("chain", "draw")).values

    strength = pd.DataFrame({
        "team": teams,
        "attack": attack_mean,
        "defense": defense_mean,
    }).sort_values("attack", ascending=False).reset_index(drop=True)

    return model, trace, strength
