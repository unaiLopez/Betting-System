"""Walk-forward validation by season.

This module contains functions only.
"""

from __future__ import annotations

import pandas as pd

from .config import FEATURE_SETS, PROB_COLS
from .models import BaseModel, LGBMModel, LogisticModel, MarketModel, MarketResidualModel


def default_models() -> list[BaseModel]:
    """The five models compared in the backtest."""
    return [
        MarketModel(),
        LogisticModel(FEATURE_SETS["fundamentals"]),
        LGBMModel(FEATURE_SETS["fundamentals"], "lgbm"),
        LGBMModel(FEATURE_SETS["fundamentals+market"], "lgbm+market"),
        MarketResidualModel(FEATURE_SETS["fundamentals"]),
    ]


def walk_forward(
    df: pd.DataFrame,
    models: list[BaseModel] | None = None,
    first_test_season: str = "2009-2010",
    warmup_seasons: int = 1,
) -> pd.DataFrame:
    """Predict every season with models trained only on the seasons before it.

    The first ``warmup_seasons`` only warm up the rating systems and are never used for training.
    Returns one row per (match, model) with the predicted probabilities.
    """
    models = models or default_models()
    seasons = sorted(df.season.unique())
    usable = seasons[warmup_seasons:]
    outputs = []
    for season in [s for s in usable if s >= first_test_season]:
        train = df[df.season.isin(usable) & (df.season < season)]
        test = df[df.season == season]
        for model in models:
            probs = model.fit_predict(train, test)
            out = pd.DataFrame(probs, columns=PROB_COLS, index=test.index)
            out["model"] = model.name
            outputs.append(out)
    preds = pd.concat(outputs)
    return preds.join(df[["match_id", "season", "date", "home_team", "away_team", "result", "result_class"]])
