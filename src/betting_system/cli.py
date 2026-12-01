"""Command line entry point: ``python -m betting_system <command>``.

This module contains functions only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import plots
from .backtest import walk_forward
from .betting import baseline_strategies, simulate_bets
from .config import DEFAULT_MIN_EDGE, FIGURES_DIR, REPORTS_DIR, SUMMARY_COLUMNS
from .data import attach_fifa, load_fifa, load_matches
from .features import build_features
from .metrics import model_scores
from .reports import render_backtest_report


def build_dataset() -> pd.DataFrame:
    """Load the raw data and compute every feature."""
    return build_features(attach_fifa(load_matches(), load_fifa()))


def run_backtest(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading data and building features...")
    df = build_dataset()
    print(f"  {len(df)} matches, seasons {df.season.min()} to {df.season.max()}")

    print("Walk-forward validation (train on past seasons, predict the next one)...")
    preds = walk_forward(df, first_test_season=args.first_test_season)
    preds.to_csv(out / "predictions.csv", index=False)

    scores = model_scores(preds)
    print("\nProbability quality (lower is better, except accuracy):")
    print(scores.round(4).to_string())

    summaries, curves = [], {}
    for name, group in preds.groupby("model", sort=False):
        result = simulate_bets(group, df, book=args.book, min_edge=args.min_edge)
        summaries.append(pd.Series(result.summary, name=name))
        if len(result.bets):
            curves[name] = result.bets.set_index("date")["profit"].cumsum()
            result.bets.to_csv(out / f"bets_{name}.csv", index=False)
    summary = pd.DataFrame(summaries).reindex(columns=SUMMARY_COLUMNS)
    print(f"\nValue betting (book={args.book}, minimum edge={args.min_edge:.0%}):")
    print(summary.round(3).to_string())

    test_matches = df[df.season.isin(preds.season.unique())]
    baselines = baseline_strategies(test_matches, book="b365" if args.book == "best" else args.book)
    print("\nNaive reference strategies (always bet the same thing):")
    print(baselines.round(3).to_string())

    first_season, last_season = preds.season.min(), preds.season.max()
    plots.plot_equity(
        curves,
        f"Cumulative profit per model · walk-forward {first_season} to {last_season} "
        f"· book {args.book}, edge > {args.min_edge:.0%}",
        out / "equity.png",
    )
    report = render_backtest_report(
        scores, summary, baselines, args.book, args.min_edge, first_season, last_season, len(test_matches)
    )
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"\nReport written to {out / 'REPORT.md'}")


def run_figures(args: argparse.Namespace) -> None:
    out = Path(args.out)
    df = build_dataset()
    preds = walk_forward(df)
    scores = model_scores(preds)

    plots.plot_outcomes(df, out / "outcomes.png")
    plots.plot_elo(df, out / "elo.png")
    plots.plot_model_scores(scores, out / "model_scores.png", n_matches=preds.match_id.nunique())
    plots.plot_calibration(preds, out / "calibration.png")
    plots.plot_roi_vs_edge(preds, df, out / "roi_vs_edge.png")

    curves = {}
    for name, group in preds.groupby("model", sort=False):
        bets = simulate_bets(group, df, book="b365", min_edge=DEFAULT_MIN_EDGE).bets
        curves[name] = bets.set_index("date")["profit"].cumsum()
    plots.plot_equity(curves, "Cumulative profit per model · Bet365 odds, edge > 3%", out / "equity.png")
    print(f"Figures written to {out}")


def run_dataset(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    build_dataset().to_csv(out, index=False)
    print(f"Dataset written to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="betting_system", description="LaLiga match forecasting and value-betting backtests."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    backtest = sub.add_parser("backtest", help="Walk-forward validation and betting simulation")
    backtest.add_argument("--book", default="b365", help="b365, bw, iw, wh, vc, ps or best (best price of the 5 books)")
    backtest.add_argument("--min-edge", type=float, default=DEFAULT_MIN_EDGE, help="Minimum expected value to bet")
    backtest.add_argument("--first-test-season", default="2009-2010")
    backtest.add_argument("--out", default=str(REPORTS_DIR))
    backtest.set_defaults(func=run_backtest)

    figures = sub.add_parser("figures", help="Regenerate the README figures")
    figures.add_argument("--out", default=str(FIGURES_DIR))
    figures.set_defaults(func=run_figures)

    dataset = sub.add_parser("dataset", help="Export the dataset with every feature to CSV")
    dataset.add_argument("--out", default=str(REPORTS_DIR / "dataset.csv"))
    dataset.set_defaults(func=run_dataset)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
