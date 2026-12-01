"""Evaluation metrics for probability forecasts and for betting performance.

This module contains functions only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import KELLY_FRACTION, MAX_STAKE, N_BOOTSTRAP, PROB_COLS

# --------------------------------------------------------------------- probability quality


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean negative log-likelihood of the observed outcomes."""
    p = np.clip(p, 1e-12, 1)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def ranked_probability_score(y: np.ndarray, p: np.ndarray) -> float:
    """RPS: the standard 1X2 metric because it respects the ordering home > draw > away."""
    onehot = np.eye(3)[y]
    cumulative_diff = np.cumsum(p, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    return float(np.mean(np.sum(cumulative_diff**2, axis=1) / 2))


def evaluate_probs(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Log-loss, RPS and accuracy of a set of 1X2 probability forecasts."""
    return {
        "log_loss": log_loss(y, p),
        "rps": ranked_probability_score(y, p),
        "accuracy": float(np.mean(p.argmax(axis=1) == y)),
    }


def model_scores(preds: pd.DataFrame) -> pd.DataFrame:
    """Score every model found in a predictions DataFrame (one row per model)."""
    rows = {
        name: evaluate_probs(group.result_class.to_numpy(), group[PROB_COLS].to_numpy())
        for name, group in preds.groupby("model", sort=False)
    }
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------- betting performance


def bootstrap_roi_interval(
    profits: np.ndarray, n_bootstrap: int = N_BOOTSTRAP, seed: int = 0
) -> tuple[float, float, float]:
    """95% bootstrap confidence interval of the mean profit per bet and P(mean profit <= 0)."""
    rng = np.random.default_rng(seed)
    resampled = rng.choice(profits, size=(n_bootstrap, len(profits))).mean(axis=1)
    return (
        float(np.percentile(resampled, 2.5)),
        float(np.percentile(resampled, 97.5)),
        float(np.mean(resampled <= 0)),
    )


def max_drawdown(profits: np.ndarray) -> float:
    """Largest peak-to-trough fall of the cumulative profit curve (in units)."""
    equity = np.cumsum(profits)
    running_peak = np.maximum.accumulate(np.r_[0, equity])[1:]
    return float(np.max(running_peak - equity))


def kelly_bankroll(
    profits: np.ndarray,
    edges: np.ndarray,
    odds: np.ndarray,
    fraction: float = KELLY_FRACTION,
    max_stake: float = MAX_STAKE,
) -> np.ndarray:
    """Bankroll after every bet using fractional Kelly staking, starting from 1."""
    stakes = np.minimum(fraction * edges / (odds - 1), max_stake)
    bankroll, history = 1.0, []
    for stake, profit in zip(stakes, profits):
        bankroll += bankroll * stake * profit
        history.append(bankroll)
    return np.array(history)
