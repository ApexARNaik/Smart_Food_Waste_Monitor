"""Small-scale simulated meal dataset generator and validator.

Generates 90 consecutive days x 3 meals (270 records) tailored to the physical
prototype scale (synthetic waste strictly bounded in [0, 2.5] kg) with
internally consistent attendance, preparation, consumption, and waste.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from ml import config
except ImportError:  # pragma: no cover - fallback when run directly
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml import config


def _select_menu(day_index: int, meal_type: str, rng: np.random.Generator) -> dict[str, float | str]:
    """Select a menu on a rotating cycle with occasional variation."""
    options = config.MENUS_BY_MEAL[meal_type]
    idx = day_index % len(options)
    if rng.random() < 0.15:
        idx = (idx + int(rng.choice([-1, 1]))) % len(options)
    return options[idx]


def generate_simulated_dataset(
    seed: int = config.RANDOM_SEED,
    num_days: int = config.NUM_DAYS,
    start_date: str = config.START_DATE,
) -> pd.DataFrame:
    """Generate a reproducible, physically consistent small-scale meal dataset."""
    rng = np.random.default_rng(seed)
    start_dt = date.fromisoformat(start_date)

    rows: list[dict[str, object]] = []
    last_week_people: dict[tuple[str, str], int] = {}
    last_week_waste_residual: dict[tuple[str, str], float] = {}

    for day_idx in range(num_days):
        current_dt = start_dt + timedelta(days=day_idx)
        day_name = current_dt.strftime("%A")
        weekday_mult = config.WEEKDAY_ATTENDANCE_MULTIPLIER[day_name]

        for meal_type in config.MEALS:
            att_low, att_high = config.ATTENDANCE_RANGE[meal_type]
            base_people = rng.integers(att_low, att_high + 1)
            number_of_people = max(1, int(round(base_people * weekday_mult)))

            menu_entry = _select_menu(day_idx, meal_type, rng)
            menu_type = str(menu_entry["name"])
            popularity = float(menu_entry["popularity"])
            portion_kg = config.PORTION_SIZE_KG[meal_type]

            slot_key = (day_name, meal_type)
            est_people = last_week_people.get(
                slot_key,
                max(1, int(round(((att_low + att_high) / 2.0) * weekday_mult))),
            )

            # Actual consumption driven by attendance, portion size, menu preference, and appetite noise
            appetite_noise = float(np.clip(rng.normal(1.0, 0.06), 0.85, 1.15))
            raw_consumed = number_of_people * portion_kg * popularity * appetite_noise
            food_consumed_kg = round(max(0.15, raw_consumed), 3)

            # Staff plan preparation from prior-week slot attendance + ~14% buffer + prep noise
            prep_noise = float(np.clip(rng.normal(1.0, 0.05), 0.88, 1.12))
            planned_raw = est_people * portion_kg * 1.14 * prep_noise

            # Unserved surplus + plate waste (4% to 9% of consumed) + weekly persistence residual
            unserved = max(0.0, planned_raw - food_consumed_kg)
            plate_waste = food_consumed_kg * float(rng.uniform(0.04, 0.09))
            prev_res = last_week_waste_residual.get(slot_key, 0.0)
            current_res = 0.35 * prev_res + float(rng.normal(0.0, 0.08))

            raw_waste = unserved + plate_waste + current_res
            food_wasted_kg = round(
                float(np.clip(raw_waste, 0.03, config.MAX_PREDICTED_WASTE_KG)),
                3,
            )

            # Enforce exact conservation: food_prepared_kg = food_consumed_kg + food_wasted_kg
            food_prepared_kg = round(food_consumed_kg + food_wasted_kg, 3)
            waste_percentage = (
                round((food_wasted_kg / food_prepared_kg) * 100.0, 2)
                if food_prepared_kg > 0
                else 0.0
            )

            last_week_people[slot_key] = number_of_people
            last_week_waste_residual[slot_key] = current_res

            session_id = f"SIM-{current_dt.strftime('%Y%m%d')}-{meal_type[:3].upper()}"
            rows.append(
                {
                    "session_id": session_id,
                    "date": current_dt.isoformat(),
                    "day_of_week": day_name,
                    "meal_type": meal_type,
                    "menu_type": menu_type,
                    "number_of_people": number_of_people,
                    "food_prepared_kg": food_prepared_kg,
                    "food_consumed_kg": food_consumed_kg,
                    "food_wasted_kg": food_wasted_kg,
                    "waste_percentage": waste_percentage,
                    "data_source": config.DATA_SOURCE_SIMULATED,
                }
            )

    df = pd.DataFrame(rows, columns=list(config.DATASET_COLUMNS))
    validate_dataset(df, expected_days=num_days)
    return df


def validate_dataset(df: pd.DataFrame, expected_days: int | None = config.NUM_DAYS) -> None:
    """Validate schema, chronological ordering, physical bounds, and simulated labels."""
    if list(df.columns) != list(config.DATASET_COLUMNS):
        raise ValueError(
            f"Column mismatch. Expected {list(config.DATASET_COLUMNS)}, got {list(df.columns)}."
        )

    if expected_days is not None:
        expected_rows = expected_days * config.MEALS_PER_DAY
        if len(df) != expected_rows:
            raise ValueError(f"Row count mismatch. Expected {expected_rows}, got {len(df)}.")

    if df.isna().any().any():
        raise ValueError("Dataset contains NaN values.")

    if not (df["data_source"] == config.DATA_SOURCE_SIMULATED).all():
        raise ValueError("All rows in simulated dataset must have data_source == 'simulated'.")

    if not df["session_id"].is_unique:
        raise ValueError("session_id values must be unique.")

    # Chronological ordering check
    dates = pd.to_datetime(df["date"]).dt.date
    unique_dates = dates.unique()
    for idx in range(1, len(unique_dates)):
        if (unique_dates[idx] - unique_dates[idx - 1]).days != 1:
            raise ValueError(
                f"Dates not consecutive between {unique_dates[idx - 1]} and {unique_dates[idx]}."
            )

    expected_weekdays = pd.to_datetime(df["date"]).dt.day_name().tolist()
    if df["day_of_week"].tolist() != expected_weekdays:
        raise ValueError("day_of_week values do not match dates.")

    # Physical consistency constraints
    if (df["number_of_people"] <= 0).any():
        raise ValueError("number_of_people must be strictly positive.")
    if (df["food_prepared_kg"] < 0).any():
        raise ValueError("food_prepared_kg must be nonnegative.")
    if (df["food_consumed_kg"] < 0).any():
        raise ValueError("food_consumed_kg must be nonnegative.")
    if (df["food_wasted_kg"] < 0).any():
        raise ValueError("food_wasted_kg must be nonnegative.")
    if (df["food_wasted_kg"] > df["food_prepared_kg"]).any():
        raise ValueError("food_wasted_kg cannot exceed food_prepared_kg.")
    if (df["food_wasted_kg"] > config.MAX_PREDICTED_WASTE_KG).any():
        raise ValueError(
            f"Simulated food_wasted_kg cannot exceed {config.MAX_PREDICTED_WASTE_KG} kg."
        )

    balance_err = (df["food_prepared_kg"] - (df["food_consumed_kg"] + df["food_wasted_kg"])).abs()
    if (balance_err > 1e-3).any():
        raise ValueError("food_prepared_kg must equal food_consumed_kg + food_wasted_kg.")


def save_dataset(
    df: pd.DataFrame,
    output_path: Path = config.SIMULATED_DATASET_PATH,
) -> Path:
    """Save the validated simulated dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    """Generate, validate, save, and summarize the small-scale simulated dataset."""
    df = generate_simulated_dataset()
    output_path = save_dataset(df)
    print("=== SIMULATED DATA (small-scale prototype bootstrap) ===")
    print(f"Rows: {len(df)} ({df['date'].min()} to {df['date'].max()})")
    print(
        f"Attendance: mean={df['number_of_people'].mean():.1f}, "
        f"min={df['number_of_people'].min()}, max={df['number_of_people'].max()}"
    )
    print(
        f"Prepared (kg): mean={df['food_prepared_kg'].mean():.3f}, "
        f"min={df['food_prepared_kg'].min():.3f}, max={df['food_prepared_kg'].max():.3f}"
    )
    print(
        f"Consumed (kg): mean={df['food_consumed_kg'].mean():.3f}, "
        f"min={df['food_consumed_kg'].min():.3f}, max={df['food_consumed_kg'].max():.3f}"
    )
    print(
        f"Wasted (kg):   mean={df['food_wasted_kg'].mean():.3f}, "
        f"min={df['food_wasted_kg'].min():.3f}, max={df['food_wasted_kg'].max():.3f}"
    )
    print(f"Waste (%):     mean={df['waste_percentage'].mean():.2f}%")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
