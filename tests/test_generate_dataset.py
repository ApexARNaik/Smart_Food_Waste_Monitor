"""Automated tests for the small-scale simulated meal dataset generator."""

from __future__ import annotations

import pandas as pd
import pytest

from ml import config
from ml.generate_dataset import (
    generate_simulated_dataset,
    save_dataset,
    validate_dataset,
)


def test_schema_and_simulated_labelling() -> None:
    df = generate_simulated_dataset()
    assert list(df.columns) == list(config.DATASET_COLUMNS)
    assert not df.isna().any().any()
    assert (df["data_source"] == config.DATA_SOURCE_SIMULATED).all()
    assert df["session_id"].is_unique


def test_row_count_and_meal_distribution() -> None:
    df = generate_simulated_dataset()
    assert len(df) == config.NUM_DAYS * config.MEALS_PER_DAY
    counts = df["meal_type"].value_counts().to_dict()
    assert counts == {"breakfast": 90, "lunch": 90, "dinner": 90}


def test_chronological_order_and_weekdays() -> None:
    df = generate_simulated_dataset()
    dates = pd.to_datetime(df["date"]).dt.date
    unique_dates = dates.unique()
    assert len(unique_dates) == config.NUM_DAYS
    for idx in range(1, len(unique_dates)):
        assert (unique_dates[idx] - unique_dates[idx - 1]).days == 1

    assert df["meal_type"].tolist() == ["breakfast", "lunch", "dinner"] * config.NUM_DAYS
    expected_weekdays = pd.to_datetime(df["date"]).dt.day_name().tolist()
    assert df["day_of_week"].tolist() == expected_weekdays


def test_physical_consistency_and_max_waste_bound() -> None:
    df = generate_simulated_dataset()
    assert (df["number_of_people"] > 0).all()
    assert (df["food_prepared_kg"] >= 0).all()
    assert (df["food_consumed_kg"] >= 0).all()
    assert (df["food_wasted_kg"] >= 0).all()
    assert (df["food_wasted_kg"] <= df["food_prepared_kg"]).all()
    assert (df["food_wasted_kg"] <= config.MAX_PREDICTED_WASTE_KG).all()

    balance = (df["food_prepared_kg"] - (df["food_consumed_kg"] + df["food_wasted_kg"])).abs()
    assert (balance < 1e-3).all()


def test_reproducibility() -> None:
    df_a = generate_simulated_dataset(seed=config.RANDOM_SEED)
    df_b = generate_simulated_dataset(seed=config.RANDOM_SEED)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_save_and_validator_rejection(tmp_path) -> None:
    df = generate_simulated_dataset()
    out = tmp_path / "sim.csv"
    save_dataset(df, out)
    reloaded = pd.read_csv(out)
    validate_dataset(reloaded, expected_days=config.NUM_DAYS)

    bad_waste = df.copy()
    bad_waste.loc[0, "food_wasted_kg"] = 2.6
    with pytest.raises(ValueError, match="exceed"):
        validate_dataset(bad_waste)
