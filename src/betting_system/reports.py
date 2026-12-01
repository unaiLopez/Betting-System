"""Markdown report generation.

This module contains functions only.
"""

from __future__ import annotations

import pandas as pd


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame (index included) as a GitHub-flavoured Markdown table."""
    df = df.reset_index()
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    separator = "|" + "---|" * len(df.columns)
    rows = [
        "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
        for row in df.values
    ]
    return "\n".join([header, separator, *rows])


def render_backtest_report(
    scores: pd.DataFrame,
    summary: pd.DataFrame,
    baselines: pd.DataFrame,
    book: str,
    min_edge: float,
    first_season: str,
    last_season: str,
    n_matches: int,
) -> str:
    """Build the Markdown backtest report."""
    return f"""# Backtest report

Generated with `python -m betting_system backtest --book {book} --min-edge {min_edge}`.

Walk-forward validation: every season from {first_season} is predicted by a model trained
only on earlier seasons. {n_matches} matches evaluated.

## Probability quality

`log_loss` and `rps` (ranked probability score): lower is better. `market` is the
bookmaker consensus (average odds with the margin removed).

{markdown_table(scores)}

## Value betting

1 unit is staked on the outcome with the highest expected value whenever
`p_model × odds − 1 > {min_edge}`. `roi_ci_*` is the 95% bootstrap confidence interval:
if it contains 0, the result cannot be told apart from luck. `kelly_final_bankroll` is the final
bankroll with fractional Kelly (¼ Kelly, max 5% per bet), starting from 1.

{markdown_table(summary)}

![Cumulative profit](equity.png)

## Naive reference strategies

{markdown_table(baselines)}

_Seasons covered: {first_season} to {last_season}._
"""
