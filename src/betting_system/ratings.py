"""Sistemas de rating secuenciales (Elo y TrueSkill 1 vs 1).

Regla de oro: el valor que se guarda para un partido es el rating *antes* de
jugarlo. Después se actualiza con el resultado. El código antiguo guardaba el
rating posterior y luego intentaba "desplazarlo", pero en la primera aparición de
cada equipo seguía filtrando el resultado.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

# --------------------------------------------------------------------------- Elo


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    home_advantage: float = 60.0
    initial: float = 1500.0
    # Los recién ascendidos suelen ser más flojos que la media de Primera.
    new_team: float = 1420.0
    # Entre temporadas se encoge el rating hacia la media (fichajes, cambios...).
    season_regression: float = 0.2


def _goal_multiplier(goal_diff: int) -> float:
    """Multiplicador de margen de victoria del World Football Elo."""
    goal_diff = abs(goal_diff)
    if goal_diff <= 1:
        return 1.0
    if goal_diff == 2:
        return 1.5
    return (11.0 + goal_diff) / 8.0


def elo_expected(rating_home: float, rating_away: float, home_advantage: float) -> float:
    return 1.0 / (1.0 + 10 ** (-(rating_home + home_advantage - rating_away) / 400.0))


def compute_elo(matches: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """Devuelve ``elo_home``, ``elo_away`` y ``elo_expected_home`` previos al partido."""
    ratings: dict[str, float] = {}
    current_season = None
    first_season = matches["season"].iloc[0] if len(matches) else None
    out = np.empty((len(matches), 3))

    rows = matches[["season", "home_team", "away_team", "home_goals", "away_goals"]].itertuples(index=False)
    for i, (season, home, away, hg, ag) in enumerate(rows):
        if season != current_season:
            if ratings:
                mean = np.mean(list(ratings.values()))
                ratings = {t: r - params.season_regression * (r - mean) for t, r in ratings.items()}
            current_season = season
        start = params.initial if season == first_season else params.new_team
        r_home = ratings.setdefault(home, start)
        r_away = ratings.setdefault(away, start)

        expected = elo_expected(r_home, r_away, params.home_advantage)
        out[i] = (r_home, r_away, expected)

        score = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = params.k * _goal_multiplier(int(hg - ag)) * (score - expected)
        ratings[home] = r_home + delta
        ratings[away] = r_away - delta

    return pd.DataFrame(out, columns=["elo_home", "elo_away", "elo_expected_home"], index=matches.index)


# --------------------------------------------------------------------- TrueSkill


@dataclass(frozen=True)
class TrueSkillParams:
    mu: float = 25.0
    sigma: float = 25.0 / 3.0
    beta: float = 25.0 / 6.0
    tau: float = 25.0 / 300.0
    draw_probability: float = 0.25  # en LaLiga ~25% de empates


@dataclass
class Rating:
    mu: float
    sigma: float


def _draw_margin(p: TrueSkillParams) -> float:
    return norm.ppf((p.draw_probability + 1.0) / 2.0) * math.sqrt(2.0) * p.beta


def _v_win(t: float, eps: float) -> float:
    x = t - eps
    denom = norm.cdf(x)
    return -x if denom < 1e-12 else norm.pdf(x) / denom


def _w_win(t: float, eps: float) -> float:
    x = t - eps
    v = _v_win(t, eps)
    return v * (v + x)


def _v_draw(t: float, eps: float) -> float:
    a, b = -eps - t, eps - t
    denom = norm.cdf(b) - norm.cdf(a)
    if denom < 1e-12:
        return -t + eps if t < 0 else -t - eps
    return (norm.pdf(a) - norm.pdf(b)) / denom


def _w_draw(t: float, eps: float) -> float:
    a, b = -eps - t, eps - t
    denom = norm.cdf(b) - norm.cdf(a)
    if denom < 1e-12:
        return 1.0
    v = _v_draw(t, eps)
    return v * v + (b * norm.pdf(b) - a * norm.pdf(a)) / denom


def rate_1vs1(
    winner: Rating, loser: Rating, drawn: bool = False, p: TrueSkillParams = TrueSkillParams()
) -> tuple[Rating, Rating]:
    """Actualización TrueSkill exacta para dos jugadores (Herbrich et al. 2007)."""
    var_w = winner.sigma**2 + p.tau**2
    var_l = loser.sigma**2 + p.tau**2
    c = math.sqrt(2 * p.beta**2 + var_w + var_l)
    t = (winner.mu - loser.mu) / c
    eps = _draw_margin(p) / c

    v, w = (_v_draw(t, eps), _w_draw(t, eps)) if drawn else (_v_win(t, eps), _w_win(t, eps))
    new_w = Rating(winner.mu + var_w / c * v, math.sqrt(var_w * max(1 - var_w / c**2 * w, 1e-9)))
    new_l = Rating(loser.mu - var_l / c * v, math.sqrt(var_l * max(1 - var_l / c**2 * w, 1e-9)))
    return new_w, new_l


def quality_1vs1(a: Rating, b: Rating, p: TrueSkillParams = TrueSkillParams()) -> float:
    c2 = 2 * p.beta**2 + a.sigma**2 + b.sigma**2
    return math.sqrt(2 * p.beta**2 / c2) * math.exp(-((a.mu - b.mu) ** 2) / (2 * c2))


def compute_trueskill(matches: pd.DataFrame, p: TrueSkillParams = TrueSkillParams()) -> pd.DataFrame:
    """TrueSkill histórico (sin reinicio) con valores previos al partido."""
    ratings: dict[str, Rating] = {}
    out = np.empty((len(matches), 5))
    rows = matches[["home_team", "away_team", "result"]].itertuples(index=False)
    for i, (home, away, result) in enumerate(rows):
        rh = ratings.setdefault(home, Rating(p.mu, p.sigma))
        ra = ratings.setdefault(away, Rating(p.mu, p.sigma))
        out[i] = (rh.mu, rh.sigma, ra.mu, ra.sigma, quality_1vs1(rh, ra, p))
        if result == "H":
            ratings[home], ratings[away] = rate_1vs1(rh, ra, p=p)
        elif result == "A":
            ratings[away], ratings[home] = rate_1vs1(ra, rh, p=p)
        else:
            ratings[home], ratings[away] = rate_1vs1(rh, ra, drawn=True, p=p)
    cols = ["ts_mu_home", "ts_sigma_home", "ts_mu_away", "ts_sigma_away", "ts_quality"]
    return pd.DataFrame(out, columns=cols, index=matches.index)
