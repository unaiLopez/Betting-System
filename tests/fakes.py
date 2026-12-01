"""Test doubles. Classes only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from betting_system.models import BaseModel


class SpyModel(BaseModel):
    """Uniform-probability model that records (and validates) what it was trained and tested on."""

    name = "spy"

    def __init__(self):
        self.calls: list[tuple[list[str], str]] = []

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        assert train.season.max() < test.season.min(), "training data must precede the test season"
        assert not set(train.match_id) & set(test.match_id), "train and test must not overlap"
        self.calls.append((sorted(train.season.unique()), test.season.iloc[0]))
        return np.full((len(test), 3), 1 / 3)
