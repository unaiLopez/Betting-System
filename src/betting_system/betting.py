"""Betting simulation: odds handling, value-betting strategy and naive baselines.

This module contains functions only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    BOOKMAKERS,
    DEFAULT_MAX_ODDS,
    DEFAULT_MIN_EDGE,
    KELLY_FRACTION,
    MAX_STAKE,
    N_BOOTSTRAP,
    PROB_COLS,
    RESULTS,
)
from .metrics import bootstrap_roi_interval, kelly_bankroll, max_drawdown
from .schemas import BetResult


def odds_matrix(df: pd.DataFrame, book: str) -> np.ndarray:
    """Home/draw/away odds as an ``(n, 3)`` array. ``best`` is the best price among the 5 main books."""
    if book == "best":
        stacked = np.stack([odds_matrix(df, b) for b in BOOKMAKERS.values()])
        return np.nanmax(stacked, axis=0)
    return df[[f"odds_{book}_{r.lower()}" for r in RESULTS]].to_numpy(dtype=float)


def simulate_bets(
    preds: pd.DataFrame,
    matches: pd.DataFrame,
    book: str = "b365",
    min_edge: float = DEFAULT_MIN_EDGE,
    max_odds: float = DEFAULT_MAX_ODDS,
    kelly_fraction: float = KELLY_FRACTION,
    max_stake: float = MAX_STAKE,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> BetResult:
    """Value betting: bet one unit only when ``p_model * odds - 1 > min_edge``.

    Being right often is not enough: if the odds already price in that probability there is no
    profit to be made. What matters is the expected value of each individual bet.
    """
    preds = preds.sort_values(["date", "match_id"], kind="mergesort")
    odds = odds_matrix(matches.loc[preds.index], book)
    probs = preds[PROB_COLS].to_numpy()
    expected_value = probs * odds - 1
    expected_value = np.where(np.isfinite(expected_value) & (odds <= max_odds), expected_value, -np.inf)
    pick = expected_value.argmax(axis=1)
    rows = np.arange(len(preds))
    chosen_edge = expected_value[rows, pick]
    mask = chosen_edge > min_edge

    bets = preds.loc[mask, ["season", "date", "home_team", "away_team", "result"]].copy()
    bets["pick"] = np.array(RESULTS)[pick[mask]]
    bets["odds"] = odds[rows, pick][mask]
    bets["prob"] = probs[rows, pick][mask]
    bets["edge"] = chosen_edge[mask]
    won = bets["pick"].to_numpy() == bets["result"].to_numpy()
    bets["profit"] = np.where(won, bets["odds"] - 1, -1.0)

    profits = bets["profit"].to_numpy()
    bankroll = kelly_bankroll(profits, bets["edge"].to_numpy(), bets["odds"].to_numpy(), kelly_fraction, max_stake)
    bets["bankroll_kelly"] = bankroll

    summary = {"book": book, "min_edge": min_edge, "matches": len(preds), "bets": int(mask.sum())}
    if len(bets):
        ci_low, ci_high, p_value = bootstrap_roi_interval(profits, n_bootstrap, seed)
        summary.update(
            {
                "hit_rate": float(won.mean()),
                "avg_odds": float(bets["odds"].mean()),
                "profit_units": float(profits.sum()),
                "roi": float(profits.mean()),
                "roi_ci_low": ci_low,
                "roi_ci_high": ci_high,
                "p_value_roi_le_0": p_value,
                "max_drawdown_units": max_drawdown(profits),
                "kelly_final_bankroll": float(bankroll[-1]),
            }
        )
    return BetResult(bets=bets, n_matches=len(preds), summary=summary)


def baseline_strategies(matches: pd.DataFrame, book: str = "b365") -> pd.DataFrame:
    """Naive reference strategies: always home, always draw, always away, favourite, underdog."""
    odds = odds_matrix(matches, book)
    valid = np.isfinite(odds).all(axis=1)
    odds, y = odds[valid], matches.loc[valid, "result_class"].to_numpy()
    rows = np.arange(len(y))
    picks = {
        "always_home": np.zeros(len(y), dtype=int),
        "always_draw": np.ones(len(y), dtype=int),
        "always_away": np.full(len(y), 2),
        "favourite": odds.argmin(axis=1),
        "underdog": odds.argmax(axis=1),
    }
    out = {}
    for name, pick in picks.items():
        profit = np.where(pick == y, odds[rows, pick] - 1, -1.0)
        out[name] = {"bets": len(y), "hit_rate": float((pick == y).mean()), "roi": float(profit.mean())}
    return pd.DataFrame(out).T
