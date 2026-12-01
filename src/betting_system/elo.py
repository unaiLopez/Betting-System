"""Elo ratings.

Golden rule: the value stored for a match is the rating *before* the match is played;
the rating is updated with the result afterwards. This module contains functions only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schemas import EloParams


def goal_multiplier(goal_diff: int) -> float:
    """Margin-of-victory multiplier of the World Football Elo ratings."""
    goal_diff = abs(goal_diff)
    if goal_diff <= 1:
        return 1.0
    if goal_diff == 2:
        return 1.5
    return (11.0 + goal_diff) / 8.0


def expected_score(rating_home: float, rating_away: float, home_advantage: float) -> float:
    """Expected score of the home team (1 = win, 0.5 = draw, 0 = loss)."""
    return 1.0 / (1.0 + 10 ** (-(rating_home + home_advantage - rating_away) / 400.0))


def compute_elo(matches: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """Return the pre-match ``elo_home``, ``elo_away`` and ``elo_expected_home`` of every match."""
    ratings: dict[str, float] = {}
    current_season = None
    first_season = matches["season"].iloc[0] if len(matches) else None
    out = np.empty((len(matches), 3))

    rows = matches[["season", "home_team", "away_team", "home_goals", "away_goals"]].itertuples(index=False)
    for i, (season, home, away, home_goals, away_goals) in enumerate(rows):
        if season != current_season:
            if ratings:
                mean = np.mean(list(ratings.values()))
                ratings = {t: r - params.season_regression * (r - mean) for t, r in ratings.items()}
            current_season = season
        start = params.initial if season == first_season else params.new_team
        rating_home = ratings.setdefault(home, start)
        rating_away = ratings.setdefault(away, start)

        expected = expected_score(rating_home, rating_away, params.home_advantage)
        out[i] = (rating_home, rating_away, expected)

        score = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
        delta = params.k * goal_multiplier(int(home_goals - away_goals)) * (score - expected)
        ratings[home] = rating_home + delta
        ratings[away] = rating_away - delta

    return pd.DataFrame(out, columns=["elo_home", "elo_away", "elo_expected_home"], index=matches.index)
