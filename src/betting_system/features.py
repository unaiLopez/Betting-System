"""Ingeniería de variables. Todo se calcula con información anterior al partido."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import RESULTS
from .ratings import compute_elo, compute_trueskill

FORM_WINDOW = 5


def implied_probabilities(odds: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Probabilidades implícitas sin margen (normalización proporcional) y overround."""
    raw = 1.0 / odds
    overround = raw.sum(axis=1)
    return raw.div(overround, axis=0), overround


def _team_long_format(m: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (partido, equipo)."""
    common = ["match_id", "season", "date"]
    home = pd.DataFrame(
        {
            **{c: m[c] for c in common},
            "team": m["home_team"],
            "opponent": m["away_team"],
            "is_home": True,
            "gf": m["home_goals"],
            "ga": m["away_goals"],
            "stf": m["home_shots_target"],
            "sta": m["away_shots_target"],
        }
    )
    away = pd.DataFrame(
        {
            **{c: m[c] for c in common},
            "team": m["away_team"],
            "opponent": m["home_team"],
            "is_home": False,
            "gf": m["away_goals"],
            "ga": m["home_goals"],
            "stf": m["away_shots_target"],
            "sta": m["home_shots_target"],
        }
    )
    long = pd.concat([home, away], ignore_index=True).sort_values(["date", "match_id", "is_home"])
    long["points"] = np.select([long.gf > long.ga, long.gf == long.ga], [3.0, 1.0], 0.0)
    long["gd"] = long.gf - long.ga
    return long.reset_index(drop=True)


def _past_mean(df: pd.DataFrame, keys: list[str], col: str, window: int | None = None) -> pd.Series:
    """Media de ``col`` en partidos previos del grupo (excluye el actual)."""
    shifted = df.groupby(keys, sort=False)[col].shift(1)
    grouped = shifted.groupby([df[k] for k in keys], sort=False)
    if window is None:
        return grouped.transform(lambda s: s.expanding().mean())
    return grouped.transform(lambda s: s.rolling(window, min_periods=1).mean())


def team_form_features(matches: pd.DataFrame, window: int = FORM_WINDOW) -> pd.DataFrame:
    long = _team_long_format(matches)

    feats = pd.DataFrame({"match_id": long.match_id, "is_home": long.is_home})
    for col in ("points", "gd", "gf", "ga", "stf", "sta"):
        feats[f"form_{col}"] = _past_mean(long, ["team"], col, window)
    feats["season_ppg"] = _past_mean(long, ["team", "season"], "points")
    feats["season_gd"] = _past_mean(long, ["team", "season"], "gd")
    feats["season_played"] = long.groupby(["team", "season"]).cumcount()
    feats["venue_ppg"] = _past_mean(long, ["team", "season", "is_home"], "points")
    feats["h2h_ppg"] = _past_mean(long, ["team", "opponent"], "points", window=6)
    feats["h2h_n"] = long.groupby(["team", "opponent"]).cumcount()
    feats["rest_days"] = long.groupby("team")["date"].diff().dt.days.clip(upper=30)

    home = feats[feats.is_home].drop(columns="is_home").set_index("match_id").add_prefix("home_")
    away = feats[~feats.is_home].drop(columns=["is_home", "h2h_ppg", "h2h_n"]).set_index("match_id")
    away = away.add_prefix("away_")
    return home.join(away).loc[matches["match_id"]].reset_index(drop=True).set_axis(matches.index)


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Añade todas las variables al DataFrame de partidos."""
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
    for r, col in zip(RESULTS, probs.columns):
        df[f"mkt_p_{r.lower()}"] = probs[col]
    df["mkt_overround"] = overround
    df["month"] = df.date.dt.month
    return df


RATING_FEATURES = [
    "elo_home", "elo_away", "elo_diff", "elo_expected_home",
    "ts_mu_home", "ts_mu_away", "ts_sigma_home", "ts_sigma_away", "ts_quality", "ts_mu_diff",
]
FIFA_FEATURES = [
    "home_fifa_overall", "away_fifa_overall", "home_fifa_attack", "away_fifa_attack",
    "home_fifa_middle", "away_fifa_middle", "home_fifa_defense", "away_fifa_defense",
    "home_fifa_budget", "away_fifa_budget", "fifa_overall_diff", "fifa_attack_diff",
    "fifa_middle_diff", "fifa_defense_diff", "fifa_budget_diff",
]
FORM_FEATURES = [
    f"{side}_{name}"
    for side in ("home", "away")
    for name in (
        "form_points", "form_gd", "form_gf", "form_ga", "form_stf", "form_sta",
        "season_ppg", "season_gd", "season_played", "venue_ppg", "rest_days",
    )
] + ["home_h2h_ppg", "home_h2h_n", "form_points_diff", "season_ppg_diff", "month"]
MARKET_FEATURES = ["mkt_p_h", "mkt_p_d", "mkt_p_a", "mkt_overround"]

FEATURE_SETS = {
    "fundamentals": RATING_FEATURES + FIFA_FEATURES + FORM_FEATURES,
    "fundamentals+market": RATING_FEATURES + FIFA_FEATURES + FORM_FEATURES + MARKET_FEATURES,
}
