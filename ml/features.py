"""Feature engineering and 7-day causal lag builders for next-meal waste prediction.

Implements Section 8.3 of Smart_Food_Waste_Monitor_PRD.md.

Expected-attendance proxy assumption:
    In historical training and test records, ``students_served`` is used as a
    proxy for ``students_expected`` (pre-meal expected attendance). In live
    operation, staff would supply an advance attendance estimate instead.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

try:
    from ml import config
except ImportError:  # pragma: no cover - fallback when run directly
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml import config

CATEGORICAL_FEATURES: tuple[str, ...] = ("weekday", "meal", "menu")

NUMERIC_FEATURES: tuple[str, ...] = (
    "students_expected",
    "food_prepared_kg",
    "lag_same_meal_last_week_kg",
    "lag_same_meal_7d_mean_kg",
    "lag_all_meals_7d_mean_kg",
    "lag_prev_meal_kg",
)

ALL_MODEL_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN: str = "food_wasted_kg"


def build_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute current-meal and strictly causal 7-day lag features.

    All lag features at row ``i`` depend only on rows ``0 .. i-1`` (no future
    data leakage). The first 21 rows (days 1–7) are warm-up history and will
    contain NaN values in the 7-day rolling lag columns.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    featured = df.copy().reset_index(drop=True)

    # Proxy assumption: use students_served as expected attendance on historical rows
    featured["students_expected"] = featured["students_served"].astype(float)

    # 1. Waste of the same meal on the same weekday last week (7 occurrences back)
    featured["lag_same_meal_last_week_kg"] = (
        featured.groupby("meal", sort=False)["food_wasted_kg"].shift(config.WARMUP_DAYS)
    )

    # 2. Mean waste of the same meal type over the previous 7 days (strictly past)
    featured["lag_same_meal_7d_mean_kg"] = featured.groupby("meal", sort=False)[
        "food_wasted_kg"
    ].transform(
        lambda s: s.shift(1).rolling(
            window=config.WARMUP_DAYS, min_periods=config.WARMUP_DAYS
        ).mean()
    )

    # 3. Mean waste across all meals in the previous 7 days (21 preceding meals)
    featured["lag_all_meals_7d_mean_kg"] = (
        featured["food_wasted_kg"]
        .shift(1)
        .rolling(window=config.WARMUP_ROWS, min_periods=config.WARMUP_ROWS)
        .mean()
    )

    # 4. Waste of the immediately preceding meal
    featured["lag_prev_meal_kg"] = featured["food_wasted_kg"].shift(1)

    return featured


def infer_next_meal_slot(history_df: pd.DataFrame) -> tuple[str, str, str]:
    """Infer (next_date_iso, next_weekday, next_meal) after the last history row."""
    last_row = history_df.iloc[-1]
    last_date = date.fromisoformat(str(last_row["date"]))
    last_meal = str(last_row["meal"])

    meals = list(config.MEALS)
    meal_idx = meals.index(last_meal)
    if meal_idx + 1 < len(meals):
        next_date = last_date
        next_meal = meals[meal_idx + 1]
    else:
        next_date = last_date + timedelta(days=1)
        next_meal = meals[0]

    return next_date.isoformat(), next_date.strftime("%A"), next_meal


def build_next_meal_feature_row(
    history_df: pd.DataFrame,
    weekday: str | None = None,
    meal: str | None = None,
    menu: str | None = None,
    students_expected: int | float | None = None,
    planned_food_prepared_kg: float | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build a single-row feature DataFrame for the meal following ``history_df``.

    Defaults for omitted meal attributes come from the same slot last week
    (21 rows prior to the target meal, i.e., ``history_df.iloc[-21]`` when
    predicting the immediate next meal), per Section 8.5 of the PRD.
    """
    if len(history_df) < config.WARMUP_ROWS:
        raise ValueError(
            f"At least {config.WARMUP_ROWS} historical rows (7 days) are required."
        )

    inferred_date, inferred_weekday, inferred_meal = infer_next_meal_slot(history_df)
    if weekday is not None and weekday != inferred_weekday:
        raise ValueError(
            f"Requested weekday '{weekday}' does not match chronological next slot "
            f"'{inferred_weekday}' ({inferred_date})."
        )
    if meal is not None and meal != inferred_meal:
        raise ValueError(
            f"Requested meal '{meal}' does not match chronological next slot "
            f"'{inferred_meal}' ({inferred_date})."
        )

    target_weekday = inferred_weekday
    target_meal = inferred_meal

    same_meal_history = history_df[history_df["meal"] == target_meal]
    if len(same_meal_history) < config.WARMUP_DAYS:
        raise ValueError(
            f"At least {config.WARMUP_DAYS} prior occurrences of '{target_meal}' are required."
        )

    # Same slot last week (7 occurrences ago for target_meal)
    same_slot_last_week = same_meal_history.iloc[-config.WARMUP_DAYS]

    target_menu = menu or str(same_slot_last_week["menu"])
    target_students = float(
        students_expected
        if students_expected is not None
        else same_slot_last_week["students_served"]
    )
    target_prepared = float(
        planned_food_prepared_kg
        if planned_food_prepared_kg is not None
        else same_slot_last_week["food_prepared_kg"]
    )

    row_dict = {
        "weekday": target_weekday,
        "meal": target_meal,
        "menu": target_menu,
        "students_expected": target_students,
        "food_prepared_kg": target_prepared,
        "lag_same_meal_last_week_kg": float(same_slot_last_week["food_wasted_kg"]),
        "lag_same_meal_7d_mean_kg": float(
            same_meal_history.tail(config.WARMUP_DAYS)["food_wasted_kg"].mean()
        ),
        "lag_all_meals_7d_mean_kg": float(
            history_df.tail(config.WARMUP_ROWS)["food_wasted_kg"].mean()
        ),
        "lag_prev_meal_kg": float(history_df.iloc[-1]["food_wasted_kg"]),
    }

    metadata = {
        "date": inferred_date,
        "weekday": target_weekday,
        "meal": target_meal,
        "menu": target_menu,
        "students_expected": int(round(target_students)),
        "planned_food_prepared_kg": round(target_prepared, 2),
        "data_source": config.DATA_SOURCE_LABEL,
    }
    return pd.DataFrame([row_dict]), metadata


def create_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn preprocessor for categorical and numeric features."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
            ("numeric", "passthrough", list(NUMERIC_FEATURES)),
        ],
        remainder="drop",
    )
