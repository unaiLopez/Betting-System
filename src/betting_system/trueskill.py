"""TrueSkill 1 vs 1 rating system (Herbrich, Minka & Graepel, 2006).

Implemented from scratch because the ``trueskill`` package no longer installs on recent Python
versions. The update equations match the reference library to within 1e-5.
This module contains functions only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from .schemas import Rating, TrueSkillParams


def draw_margin(params: TrueSkillParams) -> float:
    """Performance-difference margin below which a match is considered a draw."""
    return norm.ppf((params.draw_probability + 1.0) / 2.0) * math.sqrt(2.0) * params.beta


def v_win(t: float, eps: float) -> float:
    """Additive correction factor for the mean after a win."""
    x = t - eps
    denominator = norm.cdf(x)
    return -x if denominator < 1e-12 else norm.pdf(x) / denominator


def w_win(t: float, eps: float) -> float:
    """Multiplicative correction factor for the variance after a win."""
    x = t - eps
    v = v_win(t, eps)
    return v * (v + x)


def v_draw(t: float, eps: float) -> float:
    """Additive correction factor for the mean after a draw."""
    lower, upper = -eps - t, eps - t
    denominator = norm.cdf(upper) - norm.cdf(lower)
    if denominator < 1e-12:
        return -t + eps if t < 0 else -t - eps
    return (norm.pdf(lower) - norm.pdf(upper)) / denominator


def w_draw(t: float, eps: float) -> float:
    """Multiplicative correction factor for the variance after a draw."""
    lower, upper = -eps - t, eps - t
    denominator = norm.cdf(upper) - norm.cdf(lower)
    if denominator < 1e-12:
        return 1.0
    v = v_draw(t, eps)
    return v * v + (upper * norm.pdf(upper) - lower * norm.pdf(lower)) / denominator


def rate_1vs1(
    winner: Rating, loser: Rating, drawn: bool = False, params: TrueSkillParams = TrueSkillParams()
) -> tuple[Rating, Rating]:
    """Exact two-player TrueSkill update. With ``drawn=True`` the order of the players is irrelevant."""
    variance_winner = winner.sigma**2 + params.tau**2
    variance_loser = loser.sigma**2 + params.tau**2
    c = math.sqrt(2 * params.beta**2 + variance_winner + variance_loser)
    t = (winner.mu - loser.mu) / c
    eps = draw_margin(params) / c

    v, w = (v_draw(t, eps), w_draw(t, eps)) if drawn else (v_win(t, eps), w_win(t, eps))
    new_winner = Rating(
        winner.mu + variance_winner / c * v,
        math.sqrt(variance_winner * max(1 - variance_winner / c**2 * w, 1e-9)),
    )
    new_loser = Rating(
        loser.mu - variance_loser / c * v,
        math.sqrt(variance_loser * max(1 - variance_loser / c**2 * w, 1e-9)),
    )
    return new_winner, new_loser


def quality_1vs1(a: Rating, b: Rating, params: TrueSkillParams = TrueSkillParams()) -> float:
    """Match quality in [0, 1]: the closer the players, the higher (also a proxy for draw likelihood)."""
    c2 = 2 * params.beta**2 + a.sigma**2 + b.sigma**2
    return math.sqrt(2 * params.beta**2 / c2) * math.exp(-((a.mu - b.mu) ** 2) / (2 * c2))


def compute_trueskill(matches: pd.DataFrame, params: TrueSkillParams = TrueSkillParams()) -> pd.DataFrame:
    """Return the pre-match TrueSkill features (never reset between seasons)."""
    ratings: dict[str, Rating] = {}
    out = np.empty((len(matches), 5))
    rows = matches[["home_team", "away_team", "result"]].itertuples(index=False)
    for i, (home, away, result) in enumerate(rows):
        rating_home = ratings.setdefault(home, Rating(params.mu, params.sigma))
        rating_away = ratings.setdefault(away, Rating(params.mu, params.sigma))
        out[i] = (
            rating_home.mu,
            rating_home.sigma,
            rating_away.mu,
            rating_away.sigma,
            quality_1vs1(rating_home, rating_away, params),
        )
        if result == "H":
            ratings[home], ratings[away] = rate_1vs1(rating_home, rating_away, params=params)
        elif result == "A":
            ratings[away], ratings[home] = rate_1vs1(rating_away, rating_home, params=params)
        else:
            ratings[home], ratings[away] = rate_1vs1(rating_home, rating_away, drawn=True, params=params)
    columns = ["ts_mu_home", "ts_sigma_home", "ts_mu_away", "ts_sigma_away", "ts_quality"]
    return pd.DataFrame(out, columns=columns, index=matches.index)
