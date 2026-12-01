"""Forecasting models. Every model turns (train, test) into home/draw/away probabilities.

This module contains classes only.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    LGBM_EARLY_STOPPING_ROUNDS,
    LGBM_MIN_TREES,
    LGBM_PARAMS,
    LGBM_RESIDUAL_EARLY_STOPPING_ROUNDS,
    LGBM_RESIDUAL_MIN_TREES,
    LGBM_RESIDUAL_PARAMS,
    LOGISTIC_C,
    MARKET_FEATURES,
)


class BaseModel(ABC):
    """Interface shared by all models."""

    name: str

    @abstractmethod
    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        """Fit on ``train`` and return an ``(n_test, 3)`` array of H/D/A probabilities."""


class MarketModel(BaseModel):
    """Bookmaker consensus: implied probabilities of the average odds, margin removed."""

    name = "market"

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        return test[MARKET_FEATURES[:3]].to_numpy()


class LogisticModel(BaseModel):
    """Regularised multinomial logistic regression."""

    name = "logistic"

    def __init__(self, features: list[str]):
        self.features = features

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=LOGISTIC_C, max_iter=2000),
        )
        model.fit(train[self.features], train["result_class"])
        return model.predict_proba(test[self.features])


class LGBMModel(BaseModel):
    """LightGBM classifier.

    The number of trees is chosen by early stopping on the last training season, then the model
    is refit on the whole training set. The test set is never looked at.
    """

    params = LGBM_PARAMS
    early_stopping_rounds = LGBM_EARLY_STOPPING_ROUNDS
    min_trees = LGBM_MIN_TREES

    def __init__(self, features: list[str], name: str):
        self.features = features
        self.name = name

    def init_score(self, df: pd.DataFrame) -> np.ndarray | None:
        """Optional starting point (raw scores) the trees correct. ``None`` means start from scratch."""
        return None

    def select_n_trees(self, train: pd.DataFrame) -> int:
        """Early-stop on the last training season to find the number of trees."""
        last_season = train.season.max()
        inner_train, valid = train[train.season < last_season], train[train.season == last_season]
        fit_kwargs = {}
        if self.init_score(inner_train) is not None:
            fit_kwargs = {
                "init_score": self.init_score(inner_train),
                "eval_init_score": [self.init_score(valid)],
            }
        probe = LGBMClassifier(**self.params)
        with warnings.catch_warnings():
            # lightgbm>=4.7 prefers eval_X/eval_y; eval_set keeps working on older versions.
            warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
            probe.fit(
                inner_train[self.features],
                inner_train["result_class"],
                eval_set=[(valid[self.features], valid["result_class"])],
                callbacks=[early_stopping(self.early_stopping_rounds, verbose=False)],
                **fit_kwargs,
            )
        return max(probe.best_iteration_ or 0, self.min_trees)

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        model = LGBMClassifier(**{**self.params, "n_estimators": self.select_n_trees(train)})
        if self.init_score(train) is None:
            model.fit(train[self.features], train["result_class"])
            return model.predict_proba(test[self.features])
        model.fit(train[self.features], train["result_class"], init_score=self.init_score(train))
        raw = model.predict(test[self.features], raw_score=True) + self.init_score(test)
        return self.softmax(raw)

    @staticmethod
    def softmax(scores: np.ndarray) -> np.ndarray:
        scores = scores - scores.max(axis=1, keepdims=True)
        exponentials = np.exp(scores)
        return exponentials / exponentials.sum(axis=1, keepdims=True)


class MarketResidualModel(LGBMModel):
    """LightGBM that starts from the market probabilities and only learns corrections.

    If the features carry no extra signal, early stopping leaves the forecast almost identical to
    the market instead of inventing disagreements, which is what made the other models bet blindly.
    """

    name = "lgbm_residual"
    params = LGBM_RESIDUAL_PARAMS
    early_stopping_rounds = LGBM_RESIDUAL_EARLY_STOPPING_ROUNDS
    min_trees = LGBM_RESIDUAL_MIN_TREES

    def __init__(self, features: list[str]):
        super().__init__(features, self.name)

    def init_score(self, df: pd.DataFrame) -> np.ndarray:
        return np.log(df[MARKET_FEATURES[:3]].to_numpy().clip(1e-6))
