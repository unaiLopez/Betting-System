"""Figures for the report and the README (matplotlib, static PNG)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import PROB_COLS, simulate_bets

# Validated categorical palette, assigned in fixed order (never cycled).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
MODEL_ORDER = ["market", "lgbm_residual", "lgbm+market", "lgbm", "logistic"]
MODEL_COLORS = dict(zip(MODEL_ORDER, SERIES))
MODEL_LABELS = {
    "market": "Market (bookmaker consensus)",
    "lgbm_residual": "LightGBM residual (market + corrections)",
    "lgbm+market": "LightGBM fundamentals + market",
    "lgbm": "LightGBM fundamentals",
    "logistic": "Logistic regression",
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "axes.titlecolor": TEXT,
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


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    fig.clf()


def plot_equity(curves: dict[str, pd.Series], title: str, path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.axhline(0, color=MUTED, linewidth=1)
    for i, (name, curve) in enumerate(curves.items()):
        color = MODEL_COLORS.get(name, SERIES[i % len(SERIES)])
        ax.plot(curve.index, curve.to_numpy(), color=color, linewidth=2, label=MODEL_LABELS.get(name, name))
        ax.annotate(f" {name}", (curve.index[-1], curve.iloc[-1]), color=TEXT, fontsize=8, va="center")
    ax.set_title(title)
    ax.set_ylabel("Cumulative profit (units, 1 unit per bet)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(loc="lower left")
    _save(fig, path)


def plot_model_scores(scores: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    order = [m for m in MODEL_ORDER if m in scores.index][::-1]
    values = scores.loc[order, "log_loss"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = [SERIES[0] if m == "market" else MUTED for m in order]
    ax.barh([MODEL_LABELS.get(m, m) for m in order], values, color=colors, height=0.6)
    for y, v in enumerate(values):
        ax.text(v + 0.0005, y, f"{v:.4f}", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(values.min() - 0.01, values.max() + 0.006)
    ax.set_xlabel("Log-loss on 4,070 out-of-sample matches (lower is better)")
    ax.set_title("No model predicts better than the bookmakers")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_calibration(preds: pd.DataFrame, path: Path, models=("market", "lgbm"), bins: int = 10) -> None:
    """Reliability diagram over all three outcomes pooled."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Perfect calibration")
    edges = np.linspace(0, 0.9, bins + 1)
    for name in models:
        g = preds[preds.model == name]
        p = g[PROB_COLS].to_numpy().ravel()
        y = np.eye(3)[g.result_class.to_numpy()].ravel()
        idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        frame = pd.DataFrame({"p": p, "y": y, "bin": idx}).groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        frame = frame[frame.n >= 30]
        ax.plot(frame.p, frame.y, color=MODEL_COLORS[name], linewidth=2, marker="o", markersize=5,
                label=MODEL_LABELS[name])
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration: when we say 60%, does it happen 60% of the time?")
    ax.grid(color=GRID, linewidth=0.8)
    ax.legend(loc="upper left")
    _save(fig, path)


def plot_roi_vs_edge(preds: pd.DataFrame, matches: pd.DataFrame, path: Path, book: str = "best",
                     models=("lgbm", "lgbm+market")) -> None:
    plt = _plt()
    edges = np.round(np.arange(0.0, 0.155, 0.01), 3)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color=MUTED, linewidth=1)
    for name in models:
        g = preds[preds.model == name]
        rows = [simulate_bets(g, matches, book=book, min_edge=e, n_bootstrap=1000).summary for e in edges]
        roi = np.array([r["roi"] for r in rows]) * 100
        lo = np.array([r["roi_ci_low"] for r in rows]) * 100
        hi = np.array([r["roi_ci_high"] for r in rows]) * 100
        color = MODEL_COLORS[name]
        ax.fill_between(edges * 100, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(edges * 100, roi, color=color, linewidth=2, marker="o", markersize=4, label=MODEL_LABELS[name])
    ax.set_xlabel("Minimum expected value required to bet (%)")
    ax.set_ylabel("ROI per bet (%)")
    ax.set_title(f"ROI vs betting threshold, best odds of 5 bookmakers (shaded: 95% bootstrap CI)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(loc="lower left")
    _save(fig, path)


def plot_elo(df: pd.DataFrame, path: Path,
             teams=("Barcelona", "Real Madrid", "Ath Madrid", "Valencia", "Sevilla")) -> None:
    plt = _plt()
    long = pd.concat(
        [
            df[["date", "home_team", "elo_home"]].set_axis(["date", "team", "elo"], axis=1),
            df[["date", "away_team", "elo_away"]].set_axis(["date", "team", "elo"], axis=1),
        ]
    ).sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 5))
    for team, color in zip(teams, SERIES):
        s = long[long.team == team].set_index("date")["elo"].rolling(5, min_periods=1).mean()
        ax.plot(s.index, s.to_numpy(), color=color, linewidth=2, label=team)
    ax.set_ylabel("Elo rating (pre-match, 5-match smoothing)")
    ax.set_title("Elo ratings of the big five, 2005-2020")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(loc="upper left", ncol=5)
    _save(fig, path)


def plot_outcomes(df: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    share = pd.crosstab(df.season, df.result, normalize="index")[["H", "D", "A"]] * 100
    labels = {"H": "Home win", "D": "Draw", "A": "Away win"}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(len(share))
    x = np.arange(len(share))
    for col, color in zip(share.columns, SERIES):
        ax.bar(x, share[col], bottom=bottom, color=color, width=0.75, label=labels[col],
               edgecolor="white", linewidth=2)
        bottom += share[col].to_numpy()
    ax.set_xticks(x, [s.replace("-20", "/") for s in share.index], rotation=45, ha="right")
    ax.set_ylabel("% of matches")
    ax.set_ylim(0, 100)
    ax.set_title(f"Outcome mix per season: home teams win {share['H'].mean():.0f}% on average")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
    _save(fig, path)
