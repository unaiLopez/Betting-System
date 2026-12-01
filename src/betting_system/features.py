"""Feature engineering. Everything is computed from information available before kick-off.

This module contains functions only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FORM_WINDOW, H2H_WINDOW, MAX_REST_DAYS, RESULTS
from .elo import compute_elo
from .trueskill import compute_trueskill


def implied_probabilities(odds: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Margin-free implied probabilities (proportional normalisation) and the overround."""
    raw = 1.0 / odds
    overround = raw.sum(axis=1)
    return raw.div(overround, axis=0), overround


def team_long_format(matches: pd.DataFrame) -> pd.DataFrame:
    """Reshape matches into one row per (match, team)."""
    common = ["match_id", "season", "date"]
    home = pd.DataFrame(
        {
            **{c: matches[c] for c in common},
            "team": matches["home_team"],
            "opponent": matches["away_team"],
            "is_home": True,
            "gf": matches["home_goals"],
            "ga": matches["away_goals"],
            "stf": matches["home_shots_target"],
            "sta": matches["away_shots_target"],
        }
    )
    away = pd.DataFrame(
        {
            **{c: matches[c] for c in common},
            "team": matches["away_team"],
            "opponent": matches["home_team"],
            "is_home": False,
            "gf": matches["away_goals"],
            "ga": matches["home_goals"],
            "stf": matches["away_shots_target"],
            "sta": matches["home_shots_target"],
        }
    )
    long = pd.concat([home, away], ignore_index=True).sort_values(["date", "match_id", "is_home"])
    long["points"] = np.select([long.gf > long.ga, long.gf == long.ga], [3.0, 1.0], 0.0)
    long["gd"] = long.gf - long.ga
    return long.reset_index(drop=True)


def past_mean(df: pd.DataFrame, keys: list[str], column: str, window: int | None = None) -> pd.Series:
    """Mean of ``column`` over the previous matches of each group (the current match is excluded)."""
    shifted = df.groupby(keys, sort=False)[column].shift(1)
    grouped = shifted.groupby([df[k] for k in keys], sort=False)
    if window is None:
        return grouped.transform(lambda s: s.expanding().mean())
    return grouped.transform(lambda s: s.rolling(window, min_periods=1).mean())


def team_form_features(matches: pd.DataFrame, window: int = FORM_WINDOW) -> pd.DataFrame:
    """Recent form, season-to-date, venue, head-to-head and rest features for both teams."""
    long = team_long_format(matches)

    feats = pd.DataFrame({"match_id": long.match_id, "is_home": long.is_home})
    for column in ("points", "gd", "gf", "ga", "stf", "sta"):
        feats[f"form_{column}"] = past_mean(long, ["team"], column, window)
    feats["season_ppg"] = past_mean(long, ["team", "season"], "points")
    feats["season_gd"] = past_mean(long, ["team", "season"], "gd")
    feats["season_played"] = long.groupby(["team", "season"]).cumcount()
    feats["venue_ppg"] = past_mean(long, ["team", "season", "is_home"], "points")
    feats["h2h_ppg"] = past_mean(long, ["team", "opponent"], "points", window=H2H_WINDOW)
    feats["h2h_n"] = long.groupby(["team", "opponent"]).cumcount()
    feats["rest_days"] = long.groupby("team")["date"].diff().dt.days.clip(upper=MAX_REST_DAYS)

    home = feats[feats.is_home].drop(columns="is_home").set_index("match_id").add_prefix("home_")
    away = feats[~feats.is_home].drop(columns=["is_home", "h2h_ppg", "h2h_n"]).set_index("match_id")
    away = away.add_prefix("away_")
    return home.join(away).loc[matches["match_id"]].reset_index(drop=True).set_axis(matches.index)


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Add every feature to the matches DataFrame."""
    df = matches.copy()
    df = df.join(compute_elo(df)).join(compute_trueskill(df)).join(team_form_features(df))

    df["elo_diff"] = df.elo_home - df.elo_away
    df["ts_mu_diff"] = df.ts_mu_home - df.ts_mu_away
    for stat in ("overall", "attack", "middle", "defense", "budget"):
        if f"home_fifa_{stat}" in df:
            df[f"fifa_{stat}_diff"] = df[f"home_fifa_{stat}"] - df[f"away_fifa_{stat}"]
    df["form_points_diff"] = df.home_form_points - df.away_form_points
    df["season_ppg_diff"] = df.home_season_ppg - df.away_season_ppg

    probs, overround = implied_probabilities(df[[f"odds_avg_{r.lower()}" for r in RESULTS]])
    for result, column in zip(RESULTS, probs.columns):
        df[f"mkt_p_{result.lower()}"] = probs[column]
    df["mkt_overround"] = overround
    df["month"] = df.date.dt.month
    return df
