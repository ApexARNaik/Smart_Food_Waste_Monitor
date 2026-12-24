"""Automated tests for dual ML pipelines, leakage prevention, and recommendations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import config
from ml.features import build_causal_features, build_inference_feature_row
from ml.train_predict import (
    bound_waste_prediction,
    check_attendance_ood,
    load_dataset,
    load_trained_models,
    recommend_preparation,
    split_chronological,
    train_and_save_all,
)


def test_causal_features_prevent_future_and_current_leakage() -> None:
    df = load_dataset()
    orig = build_causal_features(df)

    # Corrupt test-period rows (last 42 rows) and verify earlier rows are identical
    split_idx = len(df) - config.TEST_ROWS
    perturbed = df.copy()
    perturbed.loc[split_idx:, "food_wasted_kg"] = 2.49
    perturbed.loc[split_idx:, "food_consumed_kg"] = 0.01
    perturbed_feat = build_causal_features(perturbed)

    hist_cols = [
        "hist_mean_cons_per_person_kg",
        "lag_7d_consumption_kg",
        "lag_7d_waste_kg",
        "rolling_7d_mean_waste_kg",
        "rolling_7d_all_meals_waste_kg",
        "lag_prev_meal_waste_kg",
        "hist_mean_waste_pct",
    ]
    pd.testing.assert_frame_equal(orig.iloc[:split_idx][hist_cols], perturbed_feat.iloc[:split_idx][hist_cols])
    # Even row split_idx's own historical features must not leak its own corrupted targets
    pd.testing.assert_series_equal(orig.iloc[split_idx][hist_cols], perturbed_feat.iloc[split_idx][hist_cols])


def test_chronological_split_sizes_and_order() -> None:
    df = load_dataset()
    featured = build_causal_features(df)
    warmup, train, val, test = split_chronological(featured)

    assert len(warmup) == 21
    assert len(train) == 165
    assert len(val) == 42
    assert len(test) == 42

    assert warmup["date"].max() < train["date"].min()
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()


def test_max_waste_bound_enforcement() -> None:
    assert bound_waste_prediction(-1.0, 4.0) == pytest.approx(0.0)
    assert bound_waste_prediction(3.8, 5.0) == pytest.approx(2.5)
    assert bound_waste_prediction(2.2, 1.5) == pytest.approx(1.5)

    arr = bound_waste_prediction(np.array([-0.5, 1.2, 4.0]), np.array([3.0, 3.0, 2.0]))
    np.testing.assert_allclose(arr, [0.0, 1.2, 2.0])


def test_unseen_date_and_missing_history_fallback() -> None:
    row_no_hist = build_inference_feature_row(
        history_df=None,
        selected_date="2027-03-15",
        meal_type="lunch",
        menu_type="Veg Biryani",
        number_of_people=9,
        proposed_prepared_kg=3.5,
    )
    assert row_no_hist.iloc[0]["day_of_week"] == "Monday"
    assert row_no_hist.iloc[0]["hist_mean_cons_per_person_kg"] == pytest.approx(
        config.PORTION_SIZE_KG["lunch"]
    )


def test_ood_attendance_and_recommendation_pipeline(tmp_path) -> None:
    is_ood_ok, _ = check_attendance_ood(10)
    assert is_ood_ok is False
    is_ood_high, msg_high = check_attendance_ood(100)
    assert is_ood_high is True
    assert "exceeds" in msg_high

    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    train_and_save_all(models_dir=models_dir, results_dir=results_dir)
    cons_model, waste_model, reg = load_trained_models(models_dir)

    rec = recommend_preparation(
        selected_date="2027-04-10",
        meal_type="dinner",
        menu_type="Dal Makhani & Rice",
        number_of_people=8,
        cons_model=cons_model,
        waste_model=waste_model,
        registry=reg,
    )
    assert rec["recommended_food_kg"] == pytest.approx(
        round(rec["predicted_consumption_kg"] * 1.05, 3)
    )
    assert 0.0 <= rec["expected_waste_kg"] <= min(2.5, rec["recommended_food_kg"])
