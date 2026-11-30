"""Modelos, validación walk-forward por temporadas y simulación de apuestas."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import BOOKMAKERS, RESULTS
from .features import FEATURE_SETS, MARKET_FEATURES

# lightgbm>=4.7 prefiere eval_X/eval_y; eval_set sigue funcionando y es compatible con versiones previas.
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

PROB_COLS = [f"p_{r.lower()}" for r in RESULTS]

LGBM_PARAMS = dict(
    objective="multiclass",
    n_estimators=2000,
    learning_rate=0.01,
    num_leaves=7,
    min_child_samples=60,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=5.0,
    random_state=42,
    verbose=-1,
)

# ------------------------------------------------------------------ métricas


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def ranked_probability_score(y: np.ndarray, p: np.ndarray) -> float:
    """RPS: métrica estándar para 1X2 porque respeta el orden H > D > A."""
    onehot = np.eye(3)[y]
    cum_diff = np.cumsum(p, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    return float(np.mean(np.sum(cum_diff**2, axis=1) / 2))


def evaluate_probs(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": log_loss(y, p),
        "rps": ranked_probability_score(y, p),
        "accuracy": float(np.mean(p.argmax(axis=1) == y)),
    }


# ------------------------------------------------------------------- modelos


class MarketModel:
    """Probabilidades implícitas del mercado (media de casas, sin margen)."""

    name = "market"

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        return test[MARKET_FEATURES[:3]].to_numpy()


class LogisticModel:
    name = "logistic"

    def __init__(self, features: list[str]):
        self.features = features

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)
        )
        model.fit(train[self.features], train["result_class"])
        return model.predict_proba(test[self.features])


class LGBMModel:
    def __init__(self, features: list[str], name: str):
        self.features = features
        self.name = name

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        # Número de árboles con early stopping sobre la última temporada de train,
        # después se reentrena con todo el train. El test nunca se mira.
        last = train.season.max()
        inner_train, valid = train[train.season < last], train[train.season == last]
        probe = LGBMClassifier(**LGBM_PARAMS)
        probe.fit(
            inner_train[self.features],
            inner_train["result_class"],
            eval_set=[(valid[self.features], valid["result_class"])],
            callbacks=[early_stopping(100, verbose=False)],
        )
        n_trees = max(probe.best_iteration_ or 0, 50)
        model = LGBMClassifier(**{**LGBM_PARAMS, "n_estimators": n_trees})
        model.fit(train[self.features], train["result_class"])
        return model.predict_proba(test[self.features])


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MarketResidualModel:
    """LightGBM que parte de las probabilidades del mercado (``init_score``) y sólo
    aprende correcciones. Si no hay señal, el early stopping lo deja casi igual que el
    mercado en lugar de inventarse diferencias, que es lo que hacía apostar a ciegas
    a los otros modelos.
    """

    name = "lgbm_residual"

    def __init__(self, features: list[str]):
        self.features = features
        self.params = {**LGBM_PARAMS, "num_leaves": 4, "min_child_samples": 100, "learning_rate": 0.005}

    @staticmethod
    def _base(df: pd.DataFrame) -> np.ndarray:
        return np.log(df[MARKET_FEATURES[:3]].to_numpy().clip(1e-6))

    def fit_predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        last = train.season.max()
        inner_train, valid = train[train.season < last], train[train.season == last]
        probe = LGBMClassifier(**self.params)
        probe.fit(
            inner_train[self.features],
            inner_train["result_class"],
            init_score=self._base(inner_train),
            eval_set=[(valid[self.features], valid["result_class"])],
            eval_init_score=[self._base(valid)],
            callbacks=[early_stopping(200, verbose=False)],
        )
        n_trees = probe.best_iteration_ or 1
        model = LGBMClassifier(**{**self.params, "n_estimators": n_trees})
        model.fit(train[self.features], train["result_class"], init_score=self._base(train))
        raw = model.predict(test[self.features], raw_score=True) + self._base(test)
        return _softmax(raw)


def default_models() -> list:
    return [
        MarketModel(),
        LogisticModel(FEATURE_SETS["fundamentals"]),
        LGBMModel(FEATURE_SETS["fundamentals"], "lgbm"),
        LGBMModel(FEATURE_SETS["fundamentals+market"], "lgbm+market"),
        MarketResidualModel(FEATURE_SETS["fundamentals"]),
    ]


def walk_forward(
    df: pd.DataFrame, models: list | None = None, first_test_season: str = "2009-2010", warmup_seasons: int = 1
) -> pd.DataFrame:
    """Para cada temporada de test entrena sólo con temporadas anteriores.

    El código antiguo usaba folds aleatorios dentro de cada temporada y además el
    índice de train se calculaba con ``~test_index`` (NOT bit a bit sobre enteros),
    con lo que el train se solapaba con el test.
    """
    models = models or default_models()
    seasons = sorted(df.season.unique())
    usable = seasons[warmup_seasons:]  # la primera temporada sólo calienta los ratings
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


def model_scores(preds: pd.DataFrame) -> pd.DataFrame:
    rows = {
        name: evaluate_probs(g.result_class.to_numpy(), g[PROB_COLS].to_numpy())
        for name, g in preds.groupby("model", sort=False)
    }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- apuestas


def odds_matrix(df: pd.DataFrame, book: str) -> np.ndarray:
    """Cuotas H/D/A. ``best`` = mejor precio entre las 5 casas con histórico completo."""
    if book == "best":
        stacked = np.stack([odds_matrix(df, b) for b in BOOKMAKERS.values()])
        return np.nanmax(stacked, axis=0)
    return df[[f"odds_{book}_{r.lower()}" for r in RESULTS]].to_numpy(dtype=float)


@dataclass
class BetResult:
    bets: pd.DataFrame
    n_matches: int
    summary: dict = field(default_factory=dict)


def simulate_bets(
    preds: pd.DataFrame,
    matches: pd.DataFrame,
    book: str = "b365",
    min_edge: float = 0.05,
    max_odds: float = 10.0,
    kelly_fraction: float = 0.25,
    max_stake: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> BetResult:
    """Apuesta de valor: sólo se apuesta si ``p_modelo * cuota - 1 > min_edge``.

    El sistema antiguo apostaba al resultado más probable cuando la prob. de victoria
    local superaba un umbral, sin mirar la cuota. Acertar mucho no sirve si las
    cuotas ya descuentan esa probabilidad: lo que importa es el valor esperado.
    """
    preds = preds.sort_values(["date", "match_id"], kind="mergesort")
    odds = odds_matrix(matches.loc[preds.index], book)
    probs = preds[PROB_COLS].to_numpy()
    ev = probs * odds - 1
    ev = np.where(np.isfinite(ev) & (odds <= max_odds), ev, -np.inf)
    pick = ev.argmax(axis=1)
    rows = np.arange(len(preds))
    chosen_ev = ev[rows, pick]
    mask = chosen_ev > min_edge

    bets = preds.loc[mask, ["season", "date", "home_team", "away_team", "result"]].copy()
    bets["pick"] = np.array(RESULTS)[pick[mask]]
    bets["odds"] = odds[rows, pick][mask]
    bets["prob"] = probs[rows, pick][mask]
    bets["edge"] = chosen_ev[mask]
    won = bets["pick"].to_numpy() == bets["result"].to_numpy()
    bets["profit"] = np.where(won, bets["odds"] - 1, -1.0)

    # Kelly fraccional sobre un bankroll que empieza en 1
    kelly = kelly_fraction * bets["edge"] / (bets["odds"] - 1)
    stakes = kelly.clip(upper=max_stake).to_numpy()
    bankroll, history = 1.0, []
    for stake, profit in zip(stakes, bets["profit"].to_numpy()):
        bankroll += bankroll * stake * profit
        history.append(bankroll)
    bets["bankroll_kelly"] = history

    summary = {"book": book, "min_edge": min_edge, "matches": len(preds), "bets": int(mask.sum())}
    if len(bets):
        rng = np.random.default_rng(seed)
        profits = bets["profit"].to_numpy()
        boot = rng.choice(profits, size=(n_bootstrap, len(profits))).mean(axis=1)
        equity = np.cumsum(profits)
        summary.update(
            {
                "hit_rate": float(won.mean()),
                "avg_odds": float(bets["odds"].mean()),
                "profit_units": float(profits.sum()),
                "roi": float(profits.mean()),
                "roi_ci_low": float(np.percentile(boot, 2.5)),
                "roi_ci_high": float(np.percentile(boot, 97.5)),
                "p_value_roi_le_0": float(np.mean(boot <= 0)),
                "max_drawdown_units": float(np.max(np.maximum.accumulate(np.r_[0, equity])[1:] - equity)),
                "kelly_final_bankroll": float(history[-1]),
            }
        )
    return BetResult(bets=bets, n_matches=len(preds), summary=summary)


def baseline_strategies(matches: pd.DataFrame, book: str = "b365") -> pd.DataFrame:
    """Estrategias tontas de referencia: siempre local, siempre favorito, siempre empate."""
    odds = odds_matrix(matches, book)
    valid = np.isfinite(odds).all(axis=1)
    odds, y = odds[valid], matches.loc[valid, "result_class"].to_numpy()
    rows = np.arange(len(y))
    picks = {
        "always_home": np.zeros(len(y), dtype=int),
        "always_draw": np.ones(len(y), dtype=int),
        "always_away": np.full(len(y), 2),
        "favourite": odds.argmin(axis=1),
        "underdog": odds.argmax(axis=1),
    }
    out = {}
    for name, pick in picks.items():
        profit = np.where(pick == y, odds[rows, pick] - 1, -1.0)
        out[name] = {"bets": len(y), "hit_rate": float((pick == y).mean()), "roi": float(profit.mean())}
    return pd.DataFrame(out).T
