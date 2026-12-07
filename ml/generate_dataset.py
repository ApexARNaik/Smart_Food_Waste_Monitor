"""Simulated canteen food waste dataset generator and validator.

Generates 60 consecutive days x 3 meals (180 rows) of simulated canteen data
following Section 8.2 of Smart_Food_Waste_Monitor_PRD.md.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from ml import config
except ImportError:  # pragma: no cover - fallback when run directly as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml import config


def _select_menu(day_index: int, meal: str, rng: np.random.Generator) -> dict[str, float | str]:
    """Select a menu on a weekly rotating cycle with occasional variation."""
    menu_options = config.MENUS_BY_MEAL[meal]
    base_idx = day_index % len(menu_options)
    # 15% chance of swapping to an adjacent menu item for realistic variety
    if rng.random() < 0.15:
        offset = int(rng.choice([-1, 1]))
        base_idx = (base_idx + offset) % len(menu_options)
    return menu_options[base_idx]


def generate_simulated_dataset(
    seed: int = config.RANDOM_SEED,
    num_days: int = config.NUM_DAYS,
    start_date: str = config.START_DATE,
) -> pd.DataFrame:
    """Generate a reproducible simulated canteen food waste dataset."""
    rng = np.random.default_rng(seed)
    start_dt = date.fromisoformat(start_date)

    rows: list[dict[str, object]] = []
    # Track slot-level history (indexed by (weekday, meal)) for weekly persistence
    last_week_attendance: dict[tuple[str, str], int] = {}
    last_week_waste_residual: dict[tuple[str, str], float] = {}

    for day_idx in range(num_days):
        current_dt = start_dt + timedelta(days=day_idx)
        weekday_name = current_dt.strftime("%A")
        weekday_mult = config.WEEKDAY_ATTENDANCE_MULTIPLIER[weekday_name]

        for meal in config.MEALS:
            base_att = config.BASE_ATTENDANCE[meal] * weekday_mult
            att_noise = rng.uniform(-config.ATTENDANCE_NOISE_PCT, config.ATTENDANCE_NOISE_PCT)
            students_served = max(1, int(round(base_att * (1.0 + att_noise))))

            menu_entry = _select_menu(day_idx, meal, rng)
            menu_name = str(menu_entry["name"])
            popularity = float(menu_entry["popularity"])
            portion_kg = config.PORTION_SIZE_KG[meal]

            slot_key = (weekday_name, meal)
            # First week has no prior week slot; use documented baseline expected attendance
            if slot_key in last_week_attendance:
                estimated_attendance = last_week_attendance[slot_key]
            else:
                estimated_attendance = int(round(base_att))

            prep_noise = float(np.clip(rng.normal(0.0, config.PREPARED_NOISE_STD), -0.08, 0.08))
            raw_prepared_kg = (
                estimated_attendance
                * portion_kg
                * config.OVERPRODUCTION_FACTOR
                * (1.0 + prep_noise)
            )
            food_prepared_kg = max(round(raw_prepared_kg, 2), 1.0)

            # Demand/consumed food depends on actual attendance, portion, and menu popularity
            nominal_consumed_kg = students_served * portion_kg * popularity
            plate_waste_pct = rng.uniform(config.PLATE_WASTE_MIN_PCT, config.PLATE_WASTE_MAX_PCT)
            plate_waste_kg = nominal_consumed_kg * plate_waste_pct

            prev_residual = last_week_waste_residual.get(slot_key, 0.0)
            random_waste_noise = float(rng.normal(0.0, config.WASTE_NOISE_STD_KG))
            # Weekly persistence combines prior slot residual with current random variation
            current_residual = (
                config.WEEKLY_PERSISTENCE_WEIGHT * prev_residual + random_waste_noise
            )

            unserved_surplus_kg = max(0.0, food_prepared_kg - nominal_consumed_kg)
            raw_wasted_kg = unserved_surplus_kg + plate_waste_kg + current_residual

            # Enforce physical validity: >= MIN_WASTE_KG and <= food_prepared_kg
            food_wasted_kg = max(config.MIN_WASTE_KG, raw_wasted_kg)
            food_wasted_kg = min(food_wasted_kg, food_prepared_kg)
            food_wasted_kg = round(food_wasted_kg, 2)

            # Update weekly slot history for next week
            last_week_attendance[slot_key] = students_served
            last_week_waste_residual[slot_key] = current_residual

            rows.append(
                {
                    "date": current_dt.isoformat(),
                    "weekday": weekday_name,
                    "meal": meal,
                    "menu": menu_name,
                    "students_served": students_served,
                    "food_prepared_kg": food_prepared_kg,
                    "food_wasted_kg": food_wasted_kg,
                    "data_source": config.DATA_SOURCE_LABEL,
                }
            )

    df = pd.DataFrame(rows, columns=list(config.REQUIRED_COLUMNS))
    validate_dataset(df, expected_days=num_days)
    return df


def validate_dataset(df: pd.DataFrame, expected_days: int = config.NUM_DAYS) -> None:
    """Validate schema, row count, chronological order, physical bounds, and labels."""
    expected_rows = expected_days * len(config.MEALS)

    if list(df.columns) != list(config.REQUIRED_COLUMNS):
        raise ValueError(
            f"Column mismatch. Expected {list(config.REQUIRED_COLUMNS)}, got {list(df.columns)}."
        )

    if len(df) != expected_rows:
        raise ValueError(f"Row count mismatch. Expected {expected_rows}, got {len(df)}.")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing (NaN) values.")

    if not (df["data_source"] == config.DATA_SOURCE_LABEL).all():
        raise ValueError("All rows must have data_source == 'simulated'.")

    # Check chronological order: 3 meals per consecutive day in breakfast, lunch, dinner order
    dates = pd.to_datetime(df["date"]).dt.date
    unique_dates = dates.unique()
    if len(unique_dates) != expected_days:
        raise ValueError(f"Expected {expected_days} unique dates, got {len(unique_dates)}.")

    for idx in range(1, len(unique_dates)):
        if (unique_dates[idx] - unique_dates[idx - 1]).days != 1:
            raise ValueError(
                f"Dates are not consecutive between {unique_dates[idx - 1]} and {unique_dates[idx]}."
            )

    expected_meal_cycle = list(config.MEALS) * expected_days
    if df["meal"].tolist() != expected_meal_cycle:
        raise ValueError("Meals are not ordered as breakfast, lunch, dinner for every day.")

    # Verify weekday column matches parsed date
    expected_weekdays = pd.to_datetime(df["date"]).dt.day_name().tolist()
    if df["weekday"].tolist() != expected_weekdays:
        raise ValueError("Weekday names do not match the corresponding dates.")

    # Physical constraints
    if (df["students_served"] <= 0).any():
        raise ValueError("students_served must be strictly positive.")
    if (df["food_prepared_kg"] <= 0).any():
        raise ValueError("food_prepared_kg must be strictly positive.")
    if (df["food_wasted_kg"] < 0).any():
        raise ValueError("food_wasted_kg must be nonnegative.")
    if (df["food_wasted_kg"] > df["food_prepared_kg"]).any():
        raise ValueError("food_wasted_kg cannot exceed food_prepared_kg.")


def save_dataset(
    df: pd.DataFrame,
    output_path: Path = config.SIMULATED_DATASET_PATH,
) -> Path:
    """Save the validated simulated dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def print_dataset_summary(df: pd.DataFrame) -> None:
    """Print summary statistics with explicit simulated-data labelling."""
    waste_pct = (df["food_wasted_kg"] / df["food_prepared_kg"]) * 100.0
    print("=== SIMULATED DATA (not real canteen measurements) ===")
    print(f"Rows: {len(df)} ({df['date'].min()} to {df['date'].max()})")
    print(
        f"Attendance (students_served): mean={df['students_served'].mean():.1f}, "
        f"min={df['students_served'].min()}, max={df['students_served'].max()}"
    )
    print(
        f"Prepared (kg): mean={df['food_prepared_kg'].mean():.2f}, "
        f"min={df['food_prepared_kg'].min():.2f}, max={df['food_prepared_kg'].max():.2f}"
    )
    print(
        f"Wasted (kg):   mean={df['food_wasted_kg'].mean():.2f}, "
        f"min={df['food_wasted_kg'].min():.2f}, max={df['food_wasted_kg'].max():.2f}"
    )
    print(
        f"Waste (% of prepared): mean={waste_pct.mean():.2f}%, "
        f"min={waste_pct.min():.2f}%, max={waste_pct.max():.2f}%"
    )


def main() -> None:
    """Generate, validate, save, and summarize the simulated dataset."""
    df = generate_simulated_dataset()
    output_path = save_dataset(df)
    print_dataset_summary(df)
    print(f"Saved simulated dataset to: {output_path}")


if __name__ == "__main__":
    main()
