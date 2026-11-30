"""Carga y normalización de los datos crudos.

Fuentes:
  * ``data/Spanish-League-Data/Season_YYYY_YYYY.csv``: resultados, estadísticas y
    cuotas de football-data.co.uk.
  * ``data/Web-Scraping-FIFA/Teams-Season/Teams Season YYYY-YYYY``: valoraciones de
    plantilla scrapeadas de sofifa.com (varias "fotos" por temporada).

Todas las fechas de ambas fuentes vienen en formato día/mes/año. El código antiguo
las parseaba como mes/día, lo que desordenaba los partidos y rompía el cruce con FIFA.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LEAGUE_DIR = DATA_DIR / "Spanish-League-Data"
FIFA_TEAMS_DIR = DATA_DIR / "Web-Scraping-FIFA" / "Teams-Season"

RESULTS = ("H", "D", "A")  # índice de clase 0, 1, 2

# Casas presentes en todas las temporadas 2005-2020 (prefijo en football-data).
BOOKMAKERS = {"B365": "b365", "BW": "bw", "IW": "iw", "WH": "wh", "VC": "vc"}

# Columnas de cuota "agregadas" del mercado; cambian de nombre en 2019-20.
MARKET_COLUMNS = {
    "max": ("BbMx", "Max"),
    "avg": ("BbAv", "Avg"),
    "ps": ("PS",),  # Pinnacle, sólo desde 2012-13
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
    "AR": "away_red",  # el diccionario antiguo lo mapeaba por error a Home_Team_Red_Cards
}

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

FIFA_STATS = {
    "Overall Score": "overall",
    "Attack Score": "attack",
    "Middle Score": "middle",
    "Defensive Score": "defense",
    "Budget": "budget",
}


def parse_dates(values: pd.Series) -> pd.Series:
    """Parsea fechas dd/mm/yy o dd/mm/yyyy (siempre día primero)."""
    values = values.astype(str).str.strip()
    four_digit_year = values.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$")
    parsed = pd.to_datetime(values.where(four_digit_year), format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(values.where(~four_digit_year), format="%d/%m/%y", errors="coerce")
    parsed = parsed.fillna(short)
    if parsed.isna().any():
        bad = values[parsed.isna()].unique()[:5]
        raise ValueError(f"Fechas no reconocidas: {list(bad)}")
    return parsed


def _season_from_filename(path: Path) -> str:
    match = re.search(r"(\d{4})\D(\d{4})", path.name)
    if not match:
        raise ValueError(f"No se puede deducir la temporada de {path.name}")
    return f"{match.group(1)}-{match.group(2)}"


def _odds_block(raw: pd.DataFrame, prefix: str, name: str) -> pd.DataFrame:
    cols = {f"{prefix}{r}": f"odds_{name}_{r.lower()}" for r in RESULTS}
    if not set(cols).issubset(raw.columns):
        return pd.DataFrame({c: np.nan for c in cols.values()}, index=raw.index)
    return raw[list(cols)].rename(columns=cols).apply(pd.to_numeric, errors="coerce")


def load_season(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="latin-1")
    raw = raw[raw["HomeTeam"].notna() & raw["FTR"].isin(RESULTS)].reset_index(drop=True)

    df = pd.DataFrame(
        {
            "season": _season_from_filename(path),
            "date": parse_dates(raw["Date"]),
            "home_team": raw["HomeTeam"].str.strip(),
            "away_team": raw["AwayTeam"].str.strip(),
            "result": raw["FTR"],
        }
    )
    for src, dst in STAT_COLUMNS.items():
        df[dst] = pd.to_numeric(raw[src], errors="coerce") if src in raw else np.nan

    blocks = [_odds_block(raw, prefix, name) for prefix, name in BOOKMAKERS.items()]
    for name, prefixes in MARKET_COLUMNS.items():
        prefix = next((p for p in prefixes if f"{p}H" in raw.columns), prefixes[0])
        blocks.append(_odds_block(raw, prefix, name))
    return pd.concat([df, *blocks], axis=1)


def load_matches(league_dir: Path = LEAGUE_DIR) -> pd.DataFrame:
    """Devuelve todos los partidos ordenados cronológicamente."""
    files = sorted(league_dir.glob("Season_*.csv"))
    if not files:
        raise FileNotFoundError(f"No hay CSVs de liga en {league_dir}")
    matches = pd.concat([load_season(f) for f in files], ignore_index=True)
    # mergesort es estable: dentro del mismo día se respeta el orden del fichero
    matches = matches.sort_values("date", kind="mergesort").reset_index(drop=True)
    matches["result_class"] = matches["result"].map({r: i for i, r in enumerate(RESULTS)})
    matches["match_id"] = np.arange(len(matches))
    return matches


def load_fifa(fifa_dir: Path = FIFA_TEAMS_DIR) -> pd.DataFrame:
    """Valoraciones FIFA por equipo y fecha de actualización (formato largo)."""
    frames = []
    for path in sorted(fifa_dir.glob("Teams Season *")):
        frame = pd.read_csv(path)
        frame["date"] = parse_dates(frame["Date"])
        unknown = set(frame["Team"]) - set(FIFA_TEAM_NAMES)
        if unknown:
            raise KeyError(f"Equipos FIFA sin mapear en {path.name}: {sorted(unknown)}")
        frame["team"] = frame["Team"].map(FIFA_TEAM_NAMES)
        frames.append(frame[["date", "team", *FIFA_STATS]].rename(columns=FIFA_STATS))
    fifa = pd.concat(frames, ignore_index=True)
    return fifa.drop_duplicates(["team", "date"]).sort_values("date").reset_index(drop=True)


def attach_fifa(matches: pd.DataFrame, fifa: pd.DataFrame) -> pd.DataFrame:
    """Añade la última foto FIFA *anterior* a la fecha del partido.

    El ETL antiguo avanzaba un snapshot por cada partido jugado, así que a las pocas
    jornadas usaba valoraciones de meses en el futuro (fuga de información).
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
            allow_exact_matches=False,  # una foto del mismo día puede ser posterior al partido
        )
        out = merged.drop(columns="fifa_date").sort_values("match_id").reset_index(drop=True)
    return out
