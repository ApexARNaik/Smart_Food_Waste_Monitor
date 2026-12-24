"""Causal feature engineering for dual consumption and waste prediction models.

All historical features for row ``i`` are computed strictly from earlier
completed meals (``0 .. i-1``), preventing any future or current-meal leakage.
Handles unseen dates and missing historical records with documented fallbacks.
"""

from __future__ import annotations

import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from ml import config
except ImportError:  # pragma: no cover - fallback when run directly
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml import config

CATEGORICAL_FEATURES: tuple[str, ...] = ("day_of_week", "meal_type", "menu_type")

DATE_NUMERIC_FEATURES: tuple[str, ...] = (
    "is_weekend",
    "day_of_year_sin",
    "day_of_year_cos",
)

CONSUMPTION_NUMERIC_FEATURES: tuple[str, ...] = DATE_NUMERIC_FEATURES + (
    "number_of_people",
    "hist_mean_cons_per_person_kg",
    "lag_7d_consumption_kg",
    "lag_7d_waste_kg",
    "rolling_7d_mean_waste_kg",
)

WASTE_NUMERIC_FEATURES: tuple[str, ...] = DATE_NUMERIC_FEATURES + (
    "number_of_people",
    "food_prepared_kg",
    "lag_7d_waste_kg",
    "rolling_7d_mean_waste_kg",
    "rolling_7d_all_meals_waste_kg",
    "lag_prev_meal_waste_kg",
    "hist_mean_waste_pct",
)

CONSUMPTION_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES + CONSUMPTION_NUMERIC_FEATURES
WASTE_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES + WASTE_NUMERIC_FEATURES

CONSUMPTION_TARGET = "food_consumed_kg"
WASTE_TARGET = "food_wasted_kg"


def compute_date_features(dt_str: str | date) -> dict[str, float | str]:
    """Extract deterministic calendar and cyclical features from any date."""
    dt = dt_str if isinstance(dt_str, date) else date.fromisoformat(str(dt_str))
    day_of_week = dt.strftime("%A")
    is_weekend = 1.0 if day_of_week in ("Saturday", "Sunday") else 0.0
    day_of_year = dt.timetuple().tm_yday
    angle = 2.0 * math.pi * (day_of_year / 365.25)
    return {
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "day_of_year_sin": math.sin(angle),
        "day_of_year_cos": math.cos(angle),
    }


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute date-derived and strictly causal historical features.

    For row ``i``, all historical features use only rows ``0 .. i-1``.
    Actual current-meal consumption and waste are never used as features.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    featured = df.copy().reset_index(drop=True)
    if "day_of_week" not in featured.columns:
        featured["day_of_week"] = pd.to_datetime(featured["date"]).dt.day_name()

    date_feats = pd.DataFrame([compute_date_features(d) for d in featured["date"]])
    featured["is_weekend"] = date_feats["is_weekend"]
    featured["day_of_year_sin"] = date_feats["day_of_year_sin"]
    featured["day_of_year_cos"] = date_feats["day_of_year_cos"]

    # Consumption per person and waste pct (only used via strictly past shift(1))
    cons_per_person = featured["food_consumed_kg"] / featured["number_of_people"].clip(lower=1)
    waste_pct = (
        featured["food_wasted_kg"] / featured["food_prepared_kg"].clip(lower=1e-6)
    ) * 100.0

    featured["_cons_per_person"] = cons_per_person
    featured["_waste_pct_tmp"] = waste_pct

    # Strictly causal expanding mean per meal_type (with portion_size fallback for very first row)
    featured["hist_mean_cons_per_person_kg"] = (
        featured.groupby("meal_type", sort=False)["_cons_per_person"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    fallback_portion = featured["meal_type"].map(config.PORTION_SIZE_KG).astype(float)
    featured["hist_mean_cons_per_person_kg"] = featured["hist_mean_cons_per_person_kg"].fillna(
        fallback_portion
    )

    featured["hist_mean_waste_pct"] = (
        featured.groupby("meal_type", sort=False)["_waste_pct_tmp"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
        .fillna(20.0)
    )

    # 7-day same-meal lags (7 occurrences back for same meal_type)
    featured["lag_7d_consumption_kg"] = featured.groupby("meal_type", sort=False)[
        "food_consumed_kg"
    ].shift(config.WARMUP_DAYS)
    featured["lag_7d_waste_kg"] = featured.groupby("meal_type", sort=False)[
        "food_wasted_kg"
    ].shift(config.WARMUP_DAYS)

    # 7-day rolling mean waste for same meal_type (strictly past)
    featured["rolling_7d_mean_waste_kg"] = featured.groupby("meal_type", sort=False)[
        "food_wasted_kg"
    ].transform(
        lambda s: s.shift(1).rolling(
            window=config.WARMUP_DAYS, min_periods=config.WARMUP_DAYS
        ).mean()
    )

    # 7-day rolling mean waste across all meals (21 preceding meals)
    featured["rolling_7d_all_meals_waste_kg"] = (
        featured["food_wasted_kg"]
        .shift(1)
        .rolling(window=config.WARMUP_ROWS, min_periods=config.WARMUP_ROWS)
        .mean()
    )

    # Immediately preceding completed meal waste
    featured["lag_prev_meal_waste_kg"] = featured["food_wasted_kg"].shift(1)

    featured = featured.drop(columns=["_cons_per_person", "_waste_pct_tmp"])
    return featured


def build_inference_feature_row(
    history_df: pd.DataFrame | None,
    selected_date: str | date,
    meal_type: str,
    menu_type: str,
    number_of_people: int,
    proposed_prepared_kg: float = 0.0,
) -> pd.DataFrame:
    """Build a single-row feature frame for any date (including unseen dates).

    Uses strictly completed historical records when available, and falls back
    gracefully to documented baseline estimates when history is missing or sparse.
    """
    if meal_type not in config.MEALS:
        raise ValueError(f"Unknown meal_type '{meal_type}'. Expected one of {config.MEALS}.")

    date_feats = compute_date_features(selected_date)
    portion_fallback = float(config.PORTION_SIZE_KG[meal_type])

    if history_df is None or history_df.empty:
        hist_cons_pp = portion_fallback
        lag_7d_cons = number_of_people * portion_fallback
        lag_7d_waste = 0.5
        roll_7d_waste = 0.5
        roll_all_waste = 0.5
        lag_prev_waste = 0.5
        hist_waste_pct = 20.0
    else:
        same_meal = history_df[history_df["meal_type"] == meal_type]
        if not same_meal.empty:
            hist_cons_pp = float(
                (same_meal["food_consumed_kg"] / same_meal["number_of_people"].clip(lower=1)).mean()
            )
            hist_waste_pct = float(
                ((same_meal["food_wasted_kg"] / same_meal["food_prepared_kg"].clip(lower=1e-6)) * 100.0).mean()
            )
            if len(same_meal) >= config.WARMUP_DAYS:
                lag_7d_cons = float(same_meal.iloc[-config.WARMUP_DAYS]["food_consumed_kg"])
                lag_7d_waste = float(same_meal.iloc[-config.WARMUP_DAYS]["food_wasted_kg"])
                roll_7d_waste = float(same_meal.tail(config.WARMUP_DAYS)["food_wasted_kg"].mean())
            else:
                lag_7d_cons = float(same_meal["food_consumed_kg"].mean())
                lag_7d_waste = float(same_meal["food_wasted_kg"].mean())
                roll_7d_waste = float(same_meal["food_wasted_kg"].mean())
        else:
            hist_cons_pp = portion_fallback
            hist_waste_pct = 20.0
            lag_7d_cons = number_of_people * portion_fallback
            lag_7d_waste = float(history_df["food_wasted_kg"].mean())
            roll_7d_waste = lag_7d_waste

        roll_all_waste = float(history_df.tail(config.WARMUP_ROWS)["food_wasted_kg"].mean())
        lag_prev_waste = float(history_df.iloc[-1]["food_wasted_kg"])

    row = {
        "day_of_week": date_feats["day_of_week"],
        "meal_type": meal_type,
        "menu_type": menu_type,
        "is_weekend": date_feats["is_weekend"],
        "day_of_year_sin": date_feats["day_of_year_sin"],
        "day_of_year_cos": date_feats["day_of_year_cos"],
        "number_of_people": float(number_of_people),
        "food_prepared_kg": float(proposed_prepared_kg),
        "hist_mean_cons_per_person_kg": hist_cons_pp,
        "lag_7d_consumption_kg": lag_7d_cons,
        "lag_7d_waste_kg": lag_7d_waste,
        "rolling_7d_mean_waste_kg": roll_7d_waste,
        "rolling_7d_all_meals_waste_kg": roll_all_waste,
        "lag_prev_meal_waste_kg": lag_prev_waste,
        "hist_mean_waste_pct": hist_waste_pct,
    }
    return pd.DataFrame([row])


def create_preprocessor(numeric_features: tuple[str, ...]) -> ColumnTransformer:
    """Create a scikit-learn preprocessor for categorical and numeric features."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
            (
                "numeric",
                StandardScaler(),
                list(numeric_features),
            ),
        ],
        remainder="drop",
    )
