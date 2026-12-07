"""Automated tests for feature engineering, temporal split, leakage, and ML pipeline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml import config
from ml.features import build_lag_features, build_next_meal_feature_row
from ml.train_predict import (
    bound_waste_prediction,
    calculate_recommendation,
    load_dataset,
    run_pipeline,
    split_dataset,
)


def test_lag_feature_correctness() -> None:
    df = load_dataset()
    featured = build_lag_features(df)

    # First 21 rows (days 1-7) must have NaN for 7-day rolling averages
    assert featured.iloc[:21]["lag_all_meals_7d_mean_kg"].isna().all()
    assert featured.iloc[:21]["lag_same_meal_7d_mean_kg"].isna().all()

    # Check row 21 (Day 8 breakfast) against manual calculations on rows 0..20
    row21 = featured.iloc[21]
    assert row21["meal"] == "breakfast"
    assert row21["lag_same_meal_last_week_kg"] == pytest.approx(df.iloc[0]["food_wasted_kg"])
    assert row21["lag_prev_meal_kg"] == pytest.approx(df.iloc[20]["food_wasted_kg"])
    assert row21["lag_all_meals_7d_mean_kg"] == pytest.approx(
        df.iloc[0:21]["food_wasted_kg"].mean()
    )
    same_meal_prev_7 = df.iloc[0:21][df.iloc[0:21]["meal"] == "breakfast"]["food_wasted_kg"]
    assert row21["lag_same_meal_7d_mean_kg"] == pytest.approx(same_meal_prev_7.mean())


def test_no_future_data_leakage() -> None:
    df = load_dataset()
    featured_orig = build_lag_features(df)

    # Corrupt all test-period waste values (rows 150..179)
    df_perturbed = df.copy()
    df_perturbed.loc[150:, "food_wasted_kg"] = 999.0
    featured_perturbed = build_lag_features(df_perturbed)

    # Rows 0..149 must be completely unaffected
    lag_cols = [
        "lag_same_meal_last_week_kg",
        "lag_same_meal_7d_mean_kg",
        "lag_all_meals_7d_mean_kg",
        "lag_prev_meal_kg",
    ]
    pd.testing.assert_frame_equal(
        featured_orig.iloc[:150][lag_cols],
        featured_perturbed.iloc[:150][lag_cols],
    )

    # Even row 150's lag features must not use row 150's own corrupted waste
    pd.testing.assert_series_equal(
        featured_orig.iloc[150][lag_cols],
        featured_perturbed.iloc[150][lag_cols],
    )


def test_temporal_split_counts_and_order() -> None:
    df = load_dataset()
    featured = build_lag_features(df)
    warmup_df, train_df, test_df = split_dataset(featured)

    assert len(warmup_df) == 21
    assert len(train_df) == 129
    assert len(test_df) == 30

    assert warmup_df["date"].max() < train_df["date"].min()
    assert train_df["date"].max() < test_df["date"].min()


def test_next_meal_feature_row_defaults_to_last_week() -> None:
    df = load_dataset()
    feat_row, meta = build_next_meal_feature_row(df)

    # Last row is 2026-11-05 Thursday dinner -> next is 2026-11-06 Friday breakfast
    assert meta["date"] == "2026-11-06"
    assert meta["weekday"] == "Friday"
    assert meta["meal"] == "breakfast"

    # Same slot last week is 21 rows from the end (index 180 - 21 = 159)
    same_slot_last_week = df.iloc[159]
    assert same_slot_last_week["weekday"] == "Friday"
    assert same_slot_last_week["meal"] == "breakfast"
    assert meta["menu"] == same_slot_last_week["menu"]
    assert meta["students_expected"] == int(same_slot_last_week["students_served"])
    assert meta["planned_food_prepared_kg"] == pytest.approx(
        float(same_slot_last_week["food_prepared_kg"])
    )
    assert feat_row.iloc[0]["lag_prev_meal_kg"] == pytest.approx(
        float(df.iloc[-1]["food_wasted_kg"])
    )
    assert feat_row.iloc[0]["lag_same_meal_last_week_kg"] == pytest.approx(
        float(same_slot_last_week["food_wasted_kg"])
    )

    # Arbitrary mismatched weekday/meal overrides must be rejected to prevent lag mismatch
    with pytest.raises(ValueError, match="chronological next slot"):
        build_next_meal_feature_row(df, weekday="Monday")
    with pytest.raises(ValueError, match="chronological next slot"):
        build_next_meal_feature_row(df, meal="dinner")


def test_prediction_bounding_and_recommendation_calculations() -> None:
    # Negative prediction bounded to 0
    assert bound_waste_prediction(-5.0, 100.0) == pytest.approx(0.0)
    # Excessive prediction bounded to planned prepared
    assert bound_waste_prediction(125.0, 100.0) == pytest.approx(100.0)

    waste, consumption, rec = calculate_recommendation(
        planned_prepared_kg=100.0,
        predicted_waste_kg=20.0,
        margin_factor=1.05,
    )
    assert waste == pytest.approx(20.0)
    assert consumption == pytest.approx(80.0)
    assert rec == pytest.approx(84.0)

    # Clamped upper bound -> 0 consumption -> 0 recommended
    waste_hi, cons_hi, rec_hi = calculate_recommendation(
        planned_prepared_kg=50.0,
        predicted_waste_kg=75.0,
    )
    assert waste_hi == pytest.approx(50.0)
    assert cons_hi == pytest.approx(0.0)
    assert rec_hi == pytest.approx(0.0)


def test_pipeline_reproducibility_and_artifacts(tmp_path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    res_a = run_pipeline(results_dir=dir_a, seed=config.RANDOM_SEED)
    res_b = run_pipeline(results_dir=dir_b, seed=config.RANDOM_SEED)

    pd.testing.assert_frame_equal(res_a["metrics"], res_b["metrics"])
    pd.testing.assert_frame_equal(res_a["test_predictions"], res_b["test_predictions"])
    assert res_a["best_model"] == res_b["best_model"]
    assert res_a["next_meal_prediction"] == res_b["next_meal_prediction"]

    # Check all 4 output files exist and carry simulated-data labelling
    for path in res_a["output_paths"].values():
        assert path.exists()

    assert (res_a["metrics"]["data_source"] == "simulated").all()
    assert (res_a["test_predictions"]["data_source"] == "simulated").all()
    next_meal_json = json.loads(
        res_a["output_paths"]["next_meal_json"].read_text(encoding="utf-8")
    )
    assert next_meal_json["data_source"] == "simulated"
    assert 0.0 <= next_meal_json["predicted_waste_kg"] <= next_meal_json["next_meal"]["planned_food_prepared_kg"]
