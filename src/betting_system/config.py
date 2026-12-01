"""Project-wide constants: paths, column mappings, feature sets, model parameters and plot styling.

This module contains constants only (no functions, no classes).
"""

from pathlib import Path

# --------------------------------------------------------------------------- paths

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
LEAGUE_DIR = DATA_DIR / "Spanish-League-Data"
FIFA_TEAMS_DIR = DATA_DIR / "Web-Scraping-FIFA" / "Teams-Season"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = ROOT_DIR / "docs" / "img"

# ------------------------------------------------------------------------ raw data

# Outcome labels; the position in the tuple is the class index (0, 1, 2).
RESULTS = ("H", "D", "A")

# Bookmakers with odds in every season 2005-2020 (football-data.co.uk prefix -> short name).
BOOKMAKERS = {"B365": "b365", "BW": "bw", "IW": "iw", "WH": "wh", "VC": "vc"}

# Aggregated market odds. Their column prefix changes in 2019-20, hence several candidates.
MARKET_COLUMNS = {
    "max": ("BbMx", "Max"),
    "avg": ("BbAv", "Avg"),
    "ps": ("PS",),  # Pinnacle, only available since 2012-13
}

STAT_COLUMNS = {
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_target",
    "AST": "away_shots_target",
    "HC": "home_corners",
    "AC": "away_corners",
    "HR": "home_red",
    "AR": "away_red",
}

# sofifa.com team names -> football-data.co.uk team names.
FIFA_TEAM_NAMES = {
    "FC Barcelona": "Barcelona",
    "Real Madrid": "Real Madrid",
    "Valencia CF": "Valencia",
    "Sevilla FC": "Sevilla",
    "Atlético Madrid": "Ath Madrid",
    "CA Osasuna": "Osasuna",
    "Villarreal CF": "Villarreal",
    "Athletic Club de Bilbao": "Ath Bilbao",
    "Real Betis": "Betis",
    "RCD Espanyol": "Espanol",
    "Real Zaragoza": "Zaragoza",
    "Deportivo de La Coruña": "La Coruna",
    "Levante UD": "Levante",
    "Getafe CF": "Getafe",
    "RC Celta": "Celta",
    "RC Recreativo de Huelva": "Recreativo",
    "Gimnàstic de Tarragona": "Gimnastic",
    "RCD Mallorca": "Mallorca",
    "Racing Santander": "Santander",
    "Real Sociedad": "Sociedad",
    "Real Valladolid CF": "Valladolid",
    "Real Murcia Club de Fútbol": "Murcia",
    "UD Almería": "Almeria",
    "Málaga CF": "Malaga",
    "CD Numancia": "Numancia",
    "Real Sporting de Gijón": "Sp Gijon",
    "CD Tenerife": "Tenerife",
    "Xerez Club Deportivo": "Xerez",
    "Hércules CF": "Hercules",
    "Granada CF": "Granada",
    "Rayo Vallecano": "Vallecano",
    "Elche CF": "Elche",
    "Córdoba CF": "Cordoba",
    "SD Eibar": "Eibar",
    "UD Las Palmas": "Las Palmas",
    "CD Leganés": "Leganes",
    "Deportivo Alavés": "Alaves",
    "Girona FC": "Girona",
    "SD Huesca": "Huesca",
}

# sofifa.com rating columns -> internal names.
FIFA_STATS = {
    "Overall Score": "overall",
    "Attack Score": "attack",
    "Middle Score": "middle",
    "Defensive Score": "defense",
    "Budget": "budget",
}

# ---------------------------------------------------------------------------- features

FORM_WINDOW = 5  # number of previous matches used for "recent form" features
H2H_WINDOW = 6  # number of previous meetings used for head-to-head features
MAX_REST_DAYS = 30  # rest days are capped to avoid pre-season outliers

PROB_COLS = [f"p_{result.lower()}" for result in RESULTS]

RATING_FEATURES = [
    "elo_home", "elo_away", "elo_diff", "elo_expected_home",
    "ts_mu_home", "ts_mu_away", "ts_sigma_home", "ts_sigma_away", "ts_quality", "ts_mu_diff",
]
FIFA_FEATURES = [
    "home_fifa_overall", "away_fifa_overall", "home_fifa_attack", "away_fifa_attack",
    "home_fifa_middle", "away_fifa_middle", "home_fifa_defense", "away_fifa_defense",
    "home_fifa_budget", "away_fifa_budget", "fifa_overall_diff", "fifa_attack_diff",
    "fifa_middle_diff", "fifa_defense_diff", "fifa_budget_diff",
]
FORM_FEATURES = [
    f"{side}_{name}"
    for side in ("home", "away")
    for name in (
        "form_points", "form_gd", "form_gf", "form_ga", "form_stf", "form_sta",
        "season_ppg", "season_gd", "season_played", "venue_ppg", "rest_days",
    )
] + ["home_h2h_ppg", "home_h2h_n", "form_points_diff", "season_ppg_diff", "month"]
MARKET_FEATURES = ["mkt_p_h", "mkt_p_d", "mkt_p_a", "mkt_overround"]

FEATURE_SETS = {
    "fundamentals": RATING_FEATURES + FIFA_FEATURES + FORM_FEATURES,
    "fundamentals+market": RATING_FEATURES + FIFA_FEATURES + FORM_FEATURES + MARKET_FEATURES,
}

# ------------------------------------------------------------------------------ models

LGBM_PARAMS = {
    "objective": "multiclass",
    "n_estimators": 2000,
    "learning_rate": 0.01,
    "num_leaves": 7,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "random_state": 42,
    "verbose": -1,
}

# The residual model is deliberately smaller and slower: it only has to learn small corrections.
LGBM_RESIDUAL_PARAMS = {
    **LGBM_PARAMS,
    "num_leaves": 4,
    "min_child_samples": 100,
    "learning_rate": 0.005,
}

LGBM_EARLY_STOPPING_ROUNDS = 100
LGBM_RESIDUAL_EARLY_STOPPING_ROUNDS = 200
LGBM_MIN_TREES = 50
LGBM_RESIDUAL_MIN_TREES = 1

LOGISTIC_C = 0.05

# ------------------------------------------------------------------------------ betting

DEFAULT_MIN_EDGE = 0.03
DEFAULT_MAX_ODDS = 10.0
KELLY_FRACTION = 0.25
MAX_STAKE = 0.05
N_BOOTSTRAP = 2000

# Columns of the betting summary table printed and written by the backtest.
SUMMARY_COLUMNS = [
    "bets", "hit_rate", "avg_odds", "profit_units", "roi", "roi_ci_low", "roi_ci_high", "kelly_final_bankroll",
]

# --------------------------------------------------------------------------- plot styling

# Categorical palette, assigned in a fixed order (never cycled).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT_COLOR = "#191919"
TEXT_COLOR_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
MUTED_COLOR = "#b3b3b3"

MODEL_ORDER = ["market", "lgbm_residual", "lgbm+market", "lgbm", "logistic"]
MODEL_COLORS = dict(zip(MODEL_ORDER, SERIES_COLORS))
MODEL_LABELS = {
    "market": "Market (bookmaker consensus)",
    "lgbm_residual": "LightGBM residual (market + corrections)",
    "lgbm+market": "LightGBM fundamentals + market",
    "lgbm": "LightGBM fundamentals",
    "logistic": "Logistic regression",
}
