"""Builders of small synthetic datasets for the tests. Functions only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_matches(results: list[tuple[str, str, int, int]], season: str = "2010-2011") -> pd.DataFrame:
    """Build a matches DataFrame from ``(home, away, home_goals, away_goals)`` tuples, one per week."""
    rows = []
    for i, (home, away, home_goals, away_goals) in enumerate(results):
        result = "H" if home_goals > away_goals else "D" if home_goals == away_goals else "A"
        rows.append(
            {
                "season": season,
                "date": pd.Timestamp("2010-09-01") + pd.Timedelta(days=7 * i),
                "home_team": home,
                "away_team": away,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "result": result,
                "home_shots_target": 5,
                "away_shots_target": 3,
                **{f"odds_avg_{r}": o for r, o in zip("hda", (2.0, 3.4, 4.0))},
            }
        )
    df = pd.DataFrame(rows)
    df["match_id"] = np.arange(len(df))
    df["result_class"] = df.result.map({"H": 0, "D": 1, "A": 2})
    return df
