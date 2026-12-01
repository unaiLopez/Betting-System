"""Figures for the report and the README (static PNGs rendered with matplotlib).

This module contains functions only; colours and labels live in ``config.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .betting import simulate_bets
from .config import (
    GRID_COLOR,
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    MUTED_COLOR,
    PROB_COLS,
    SERIES_COLORS,
    TEXT_COLOR,
    TEXT_COLOR_SECONDARY,
)


def get_pyplot():
    """Import matplotlib with a headless backend and the project style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.edgecolor": MUTED_COLOR,
            "axes.labelcolor": TEXT_COLOR_SECONDARY,
            "xtick.color": TEXT_COLOR_SECONDARY,
            "ytick.color": TEXT_COLOR_SECONDARY,
            "axes.titlecolor": TEXT_COLOR,
            "axes.titlesize": 12,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "font.size": 9,
        }
    )
    return plt


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    fig.clf()


def plot_equity(curves: dict[str, pd.Series], title: str, path: Path) -> None:
    """Cumulative profit curves, one per model."""
    plt = get_pyplot()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.axhline(0, color=MUTED_COLOR, linewidth=1)
    for i, (name, curve) in enumerate(curves.items()):
        color = MODEL_COLORS.get(name, SERIES_COLORS[i % len(SERIES_COLORS)])
        ax.plot(curve.index, curve.to_numpy(), color=color, linewidth=2, label=MODEL_LABELS.get(name, name))
        ax.annotate(f" {name}", (curve.index[-1], curve.iloc[-1]), color=TEXT_COLOR, fontsize=8, va="center")
    ax.set_title(title)
    ax.set_ylabel("Cumulative profit (units, 1 unit per bet)")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.legend(loc="lower left")
    save_figure(fig, path)


def plot_model_scores(scores: pd.DataFrame, path: Path, n_matches: int) -> None:
    """Horizontal bars of the log-loss of every model (the market is highlighted)."""
    plt = get_pyplot()
    order = [m for m in MODEL_ORDER if m in scores.index][::-1]
    values = scores.loc[order, "log_loss"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = [SERIES_COLORS[0] if m == "market" else MUTED_COLOR for m in order]
    ax.barh([MODEL_LABELS.get(m, m) for m in order], values, color=colors, height=0.6)
    for y, value in enumerate(values):
        ax.text(value + 0.0005, y, f"{value:.4f}", va="center", color=TEXT_COLOR, fontsize=9)
    ax.set_xlim(values.min() - 0.01, values.max() + 0.006)
    ax.set_xlabel(f"Log-loss on {n_matches:,} out-of-sample matches (lower is better)")
    ax.set_title("No model predicts better than the bookmakers")
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    save_figure(fig, path)


def plot_calibration(preds: pd.DataFrame, path: Path, models=("market", "lgbm"), bins: int = 10) -> None:
    """Reliability diagram with the three outcomes pooled."""
    plt = get_pyplot()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color=MUTED_COLOR, linewidth=1, linestyle="--", label="Perfect calibration")
    edges = np.linspace(0, 0.9, bins + 1)
    for name in models:
        group = preds[preds.model == name]
        p = group[PROB_COLS].to_numpy().ravel()
        y = np.eye(3)[group.result_class.to_numpy()].ravel()
        bin_index = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        frame = (
            pd.DataFrame({"p": p, "y": y, "bin": bin_index})
            .groupby("bin")
            .agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        )
        frame = frame[frame.n >= 30]
        ax.plot(
            frame.p, frame.y, color=MODEL_COLORS[name], linewidth=2, marker="o", markersize=5,
            label=MODEL_LABELS[name],
        )
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration: when we say 60%, does it happen 60% of the time?")
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.legend(loc="upper left")
    save_figure(fig, path)


def plot_roi_vs_edge(
    preds: pd.DataFrame, matches: pd.DataFrame, path: Path, book: str = "best", models=("lgbm", "lgbm+market")
) -> None:
    """ROI as a function of the minimum edge required to bet, with bootstrap confidence bands."""
    plt = get_pyplot()
    edges = np.round(np.arange(0.0, 0.155, 0.01), 3)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color=MUTED_COLOR, linewidth=1)
    for name in models:
        group = preds[preds.model == name]
        rows = [simulate_bets(group, matches, book=book, min_edge=e, n_bootstrap=1000).summary for e in edges]
        roi = np.array([r["roi"] for r in rows]) * 100
        low = np.array([r["roi_ci_low"] for r in rows]) * 100
        high = np.array([r["roi_ci_high"] for r in rows]) * 100
        color = MODEL_COLORS[name]
        ax.fill_between(edges * 100, low, high, color=color, alpha=0.15, linewidth=0)
        ax.plot(edges * 100, roi, color=color, linewidth=2, marker="o", markersize=4, label=MODEL_LABELS[name])
    ax.set_xlabel("Minimum expected value required to bet (%)")
    ax.set_ylabel("ROI per bet (%)")
    ax.set_title("ROI vs betting threshold, best odds of 5 bookmakers (shaded: 95% bootstrap CI)")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.legend(loc="lower left")
    save_figure(fig, path)


def plot_elo(
    df: pd.DataFrame, path: Path, teams=("Barcelona", "Real Madrid", "Ath Madrid", "Valencia", "Sevilla")
) -> None:
    """Smoothed pre-match Elo of a handful of teams over time."""
    plt = get_pyplot()
    long = pd.concat(
        [
            df[["date", "home_team", "elo_home"]].set_axis(["date", "team", "elo"], axis=1),
            df[["date", "away_team", "elo_away"]].set_axis(["date", "team", "elo"], axis=1),
        ]
    ).sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 5))
    for team, color in zip(teams, SERIES_COLORS):
        series = long[long.team == team].set_index("date")["elo"].rolling(5, min_periods=1).mean()
        ax.plot(series.index, series.to_numpy(), color=color, linewidth=2, label=team)
    ax.set_ylabel("Elo rating (pre-match, 5-match smoothing)")
    ax.set_title("Elo ratings of the big five, 2005-2020")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.legend(loc="upper left", ncol=5)
    save_figure(fig, path)


def plot_outcomes(df: pd.DataFrame, path: Path) -> None:
    """Stacked bars with the share of home wins, draws and away wins per season."""
    plt = get_pyplot()
    share = pd.crosstab(df.season, df.result, normalize="index")[["H", "D", "A"]] * 100
    labels = {"H": "Home win", "D": "Draw", "A": "Away win"}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(len(share))
    x = np.arange(len(share))
    for column, color in zip(share.columns, SERIES_COLORS):
        ax.bar(
            x, share[column], bottom=bottom, color=color, width=0.75, label=labels[column],
            edgecolor="white", linewidth=2,
        )
        bottom += share[column].to_numpy()
    ax.set_xticks(x, [s.replace("-20", "/") for s in share.index], rotation=45, ha="right")
    ax.set_ylabel("% of matches")
    ax.set_ylim(0, 100)
    ax.set_title(f"Outcome mix per season: home teams win {share['H'].mean():.0f}% on average")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
    save_figure(fig, path)
