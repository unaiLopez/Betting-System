"""Loading and normalisation of the raw data.

Sources:
  * ``data/Spanish-League-Data/Season_YYYY_YYYY.csv``: results, match statistics and odds
    from football-data.co.uk.
  * ``data/Web-Scraping-FIFA/Teams-Season/Teams Season YYYY-YYYY``: squad ratings scraped from
    sofifa.com (several snapshots per season).

Dates in both sources are day-first (dd/mm/yy or dd/mm/yyyy). Parsing them month-first would
scramble the match order and break every join by date.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    BOOKMAKERS,
    FIFA_STATS,
    FIFA_TEAM_NAMES,
    FIFA_TEAMS_DIR,
    LEAGUE_DIR,
    MARKET_COLUMNS,
    RESULTS,
    STAT_COLUMNS,
)


def parse_dates(values: pd.Series) -> pd.Series:
    """Parse dd/mm/yy or dd/mm/yyyy dates (always day first)."""
    values = values.astype(str).str.strip()
    four_digit_year = values.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$")
    parsed = pd.to_datetime(values.where(four_digit_year), format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(values.where(~four_digit_year), format="%d/%m/%y", errors="coerce")
    parsed = parsed.fillna(short)
    if parsed.isna().any():
        bad = values[parsed.isna()].unique()[:5]
        raise ValueError(f"Unrecognised dates: {list(bad)}")
    return parsed


def season_from_filename(path: Path) -> str:
    """Extract the ``YYYY-YYYY`` season label from a file name."""
    match = re.search(r"(\d{4})\D(\d{4})", path.name)
    if not match:
        raise ValueError(f"Cannot infer the season from {path.name}")
    return f"{match.group(1)}-{match.group(2)}"


def odds_block(raw: pd.DataFrame, prefix: str, name: str) -> pd.DataFrame:
    """Home/draw/away odds of one bookmaker; NaN columns when the season does not have them."""
    columns = {f"{prefix}{result}": f"odds_{name}_{result.lower()}" for result in RESULTS}
    if not set(columns).issubset(raw.columns):
        return pd.DataFrame({column: np.nan for column in columns.values()}, index=raw.index)
    return raw[list(columns)].rename(columns=columns).apply(pd.to_numeric, errors="coerce")


def load_season(path: Path) -> pd.DataFrame:
    """Load one season CSV into the normalised match format."""
    raw = pd.read_csv(path, encoding="latin-1")
    raw = raw[raw["HomeTeam"].notna() & raw["FTR"].isin(RESULTS)].reset_index(drop=True)

    df = pd.DataFrame(
        {
            "season": season_from_filename(path),
            "date": parse_dates(raw["Date"]),
            "home_team": raw["HomeTeam"].str.strip(),
            "away_team": raw["AwayTeam"].str.strip(),
            "result": raw["FTR"],
        }
    )
    for source, target in STAT_COLUMNS.items():
        df[target] = pd.to_numeric(raw[source], errors="coerce") if source in raw else np.nan

    blocks = [odds_block(raw, prefix, name) for prefix, name in BOOKMAKERS.items()]
    for name, prefixes in MARKET_COLUMNS.items():
        prefix = next((p for p in prefixes if f"{p}H" in raw.columns), prefixes[0])
        blocks.append(odds_block(raw, prefix, name))
    return pd.concat([df, *blocks], axis=1)


def load_matches(league_dir: Path = LEAGUE_DIR) -> pd.DataFrame:
    """Return every match in chronological order."""
    files = sorted(league_dir.glob("Season_*.csv"))
    if not files:
        raise FileNotFoundError(f"No league CSV files found in {league_dir}")
    matches = pd.concat([load_season(f) for f in files], ignore_index=True)
    # mergesort is stable: matches played on the same day keep the order of the source file.
    matches = matches.sort_values("date", kind="mergesort").reset_index(drop=True)
    matches["result_class"] = matches["result"].map({r: i for i, r in enumerate(RESULTS)})
    matches["match_id"] = np.arange(len(matches))
    return matches


def load_fifa(fifa_dir: Path = FIFA_TEAMS_DIR) -> pd.DataFrame:
    """Load FIFA team ratings by team and snapshot date (long format)."""
    frames = []
    for path in sorted(fifa_dir.glob("Teams Season *")):
        frame = pd.read_csv(path)
        frame["date"] = parse_dates(frame["Date"])
        unknown = set(frame["Team"]) - set(FIFA_TEAM_NAMES)
        if unknown:
            raise KeyError(f"Unmapped FIFA team names in {path.name}: {sorted(unknown)}")
        frame["team"] = frame["Team"].map(FIFA_TEAM_NAMES)
        frames.append(frame[["date", "team", *FIFA_STATS]].rename(columns=FIFA_STATS))
    fifa = pd.concat(frames, ignore_index=True)
    return fifa.drop_duplicates(["team", "date"]).sort_values("date").reset_index(drop=True)


def attach_fifa(matches: pd.DataFrame, fifa: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest FIFA snapshot published strictly *before* each match.

    Using the snapshot of the match day (or a later one) would leak information from the future.
    """
    out = matches
    for side in ("home", "away"):
        right = fifa.rename(columns={c: f"{side}_fifa_{c}" for c in FIFA_STATS.values()})
        right = right.rename(columns={"team": f"{side}_team", "date": "fifa_date"})
        left = out.sort_values("date", kind="mergesort")
        merged = pd.merge_asof(
            left,
            right.sort_values("fifa_date"),
            left_on="date",
            right_on="fifa_date",
            by=f"{side}_team",
            direction="backward",
            allow_exact_matches=False,  # a same-day snapshot may have been taken after the match
        )
        out = merged.drop(columns="fifa_date").sort_values("match_id").reset_index(drop=True)
    return out
