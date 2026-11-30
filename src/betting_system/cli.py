"""Command line entry point: ``python -m betting_system <command>``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .backtest import baseline_strategies, model_scores, simulate_bets, walk_forward
from .data import attach_fifa, load_fifa, load_matches
from .features import build_features

ROOT = Path(__file__).resolve().parents[2]


def build_dataset() -> pd.DataFrame:
    return build_features(attach_fifa(load_matches(), load_fifa()))


def _md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.values]
    return "\n".join([header, sep, *rows])


def run_backtest(args: argparse.Namespace) -> None:
    from .plots import plot_equity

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
    cols = ["bets", "hit_rate", "avg_odds", "profit_units", "roi", "roi_ci_low", "roi_ci_high", "kelly_final_bankroll"]
    summary = pd.DataFrame(summaries).reindex(columns=cols)
    print(f"\nValue betting (book={args.book}, minimum edge={args.min_edge:.0%}):")
    print(summary.round(3).to_string())

    test_matches = df[df.season.isin(preds.season.unique())]
    baselines = baseline_strategies(test_matches, book="b365" if args.book == "best" else args.book)
    print("\nNaive reference strategies (always bet the same thing):")
    print(baselines.round(3).to_string())

    plot_equity(
        curves,
        f"Cumulative profit per model · walk-forward {preds.season.min()} to {preds.season.max()} "
        f"· book {args.book}, edge > {args.min_edge:.0%}",
        out / "equity.png",
    )

    report = f"""# Backtest report

Generated with `python -m betting_system backtest --book {args.book} --min-edge {args.min_edge}`.

Walk-forward validation: every season from {preds.season.min()} is predicted by a model trained
only on earlier seasons. {len(test_matches)} matches evaluated.

## Probability quality

`log_loss` and `rps` (ranked probability score): lower is better. `market` is the
bookmaker consensus (average odds with the margin removed).

{_md_table(scores)}

## Value betting

1 unit is staked on the outcome with the highest expected value whenever
`p_model × odds − 1 > {args.min_edge}`. `roi_ci_*` is the 95% bootstrap confidence interval:
if it contains 0, the result cannot be told apart from luck. `kelly_final_bankroll` is the final
bankroll with fractional Kelly (¼ Kelly, max 5% per bet), starting from 1.

{_md_table(summary)}

![Cumulative profit](equity.png)

## Naive reference strategies

{_md_table(baselines)}
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"\nReport written to {out / 'REPORT.md'}")


def run_figures(args: argparse.Namespace) -> None:
    from . import plots

    out = Path(args.out)
    df = build_dataset()
    preds = walk_forward(df)
    scores = model_scores(preds)

    plots.plot_outcomes(df, out / "outcomes.png")
    plots.plot_elo(df, out / "elo.png")
    plots.plot_model_scores(scores, out / "model_scores.png")
    plots.plot_calibration(preds, out / "calibration.png")
    plots.plot_roi_vs_edge(preds, df, out / "roi_vs_edge.png")

    curves = {}
    for name, group in preds.groupby("model", sort=False):
        bets = simulate_bets(group, df, book="b365", min_edge=0.03).bets
        curves[name] = bets.set_index("date")["profit"].cumsum()
    plots.plot_equity(curves, "Cumulative profit per model · Bet365 odds, edge > 3%", out / "equity.png")
    print(f"Figures written to {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="betting_system", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="Walk-forward validation and betting simulation")
    bt.add_argument("--book", default="b365", help="b365, bw, iw, wh, vc, ps or best (best price of the 5 books)")
    bt.add_argument("--min-edge", type=float, default=0.03, help="Minimum expected value required to bet")
    bt.add_argument("--first-test-season", default="2009-2010")
    bt.add_argument("--out", default=str(ROOT / "reports"))
    bt.set_defaults(func=run_backtest)

    fg = sub.add_parser("figures", help="Regenerate the README figures")
    fg.add_argument("--out", default=str(ROOT / "docs" / "img"))
    fg.set_defaults(func=run_figures)

    ds = sub.add_parser("dataset", help="Export the dataset with every feature to CSV")
    ds.add_argument("--out", default=str(ROOT / "reports" / "dataset.csv"))
    ds.set_defaults(
        func=lambda a: (Path(a.out).parent.mkdir(parents=True, exist_ok=True), build_dataset().to_csv(a.out, index=False))
    )

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
