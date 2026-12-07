"""Automated tests for the simulated food waste dataset generator."""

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
    assert list(df.columns) == list(config.REQUIRED_COLUMNS)
    assert not df.isna().any().any()
    assert (df["data_source"] == "simulated").all()


def test_row_count_and_meal_distribution() -> None:
    df = generate_simulated_dataset()
    assert len(df) == 180
    counts = df["meal"].value_counts().to_dict()
    assert counts == {"breakfast": 60, "lunch": 60, "dinner": 60}


def test_chronological_order_and_weekdays() -> None:
    df = generate_simulated_dataset()
    dates = pd.to_datetime(df["date"]).dt.date
    unique_dates = dates.unique()
    assert len(unique_dates) == 60
    for idx in range(1, len(unique_dates)):
        assert (unique_dates[idx] - unique_dates[idx - 1]).days == 1

    assert df["meal"].tolist() == ["breakfast", "lunch", "dinner"] * 60
    expected_weekdays = pd.to_datetime(df["date"]).dt.day_name().tolist()
    assert df["weekday"].tolist() == expected_weekdays


def test_physical_constraints_and_realistic_waste_range() -> None:
    df = generate_simulated_dataset()
    assert (df["students_served"] > 0).all()
    assert (df["food_prepared_kg"] > 0).all()
    assert (df["food_wasted_kg"] >= 0).all()
    assert (df["food_wasted_kg"] <= df["food_prepared_kg"]).all()

    waste_pct = (df["food_wasted_kg"] / df["food_prepared_kg"]) * 100.0
    assert 5.0 <= waste_pct.mean() <= 25.0


def test_reproducibility() -> None:
    df_first = generate_simulated_dataset(seed=config.RANDOM_SEED)
    df_second = generate_simulated_dataset(seed=config.RANDOM_SEED)
    pd.testing.assert_frame_equal(df_first, df_second)


def test_save_and_reload(tmp_path) -> None:
    df = generate_simulated_dataset()
    out_file = tmp_path / "food_waste_simulated.csv"
    save_dataset(df, out_file)
    assert out_file.exists()
    reloaded = pd.read_csv(out_file)
    validate_dataset(reloaded)
    assert len(reloaded) == 180


def test_validator_rejects_invalid_data() -> None:
    df = generate_simulated_dataset()

    bad_source = df.copy()
    bad_source.loc[0, "data_source"] = "real"
    with pytest.raises(ValueError, match="data_source"):
        validate_dataset(bad_source)

    bad_waste = df.copy()
    bad_waste.loc[0, "food_wasted_kg"] = bad_waste.loc[0, "food_prepared_kg"] + 1.0
    with pytest.raises(ValueError, match="exceed"):
        validate_dataset(bad_waste)
