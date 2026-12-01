"""Typed containers shared across the package.

This module contains dataclasses only (no functions, no constants).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class EloParams:
    """Hyperparameters of the Elo rating system."""

    k: float = 20.0
    home_advantage: float = 60.0
    initial: float = 1500.0
    # Newly promoted teams tend to be weaker than the average first-division team.
    new_team: float = 1420.0
    # Between seasons ratings shrink towards the mean (transfers, managerial changes...).
    season_regression: float = 0.2


@dataclass(frozen=True)
class TrueSkillParams:
    """Hyperparameters of the TrueSkill rating system."""

    mu: float = 25.0
    sigma: float = 25.0 / 3.0
    beta: float = 25.0 / 6.0
    tau: float = 25.0 / 300.0
    draw_probability: float = 0.25  # roughly 25% of LaLiga matches end in a draw


@dataclass
class Rating:
    """A Gaussian skill belief: mean and standard deviation."""

    mu: float
    sigma: float


@dataclass
class BetResult:
    """Outcome of a betting simulation."""

    bets: pd.DataFrame
    n_matches: int
    summary: dict = field(default_factory=dict)
