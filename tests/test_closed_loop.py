"""Automated tests for SQLite persistence, session finalization, feedback, and retraining."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from ml import config
from ml.feedback import (
    finalize_meal_session,
    get_feedback_cons_per_person,
    retrain_candidate_models,
    rollback_model,
    validate_finalization,
)
from ml.train_predict import train_and_save_all
from storage import database


def _valid_snapshot(weight_g: float = 850.0) -> dict:
    return {
        "connected": True,
        "is_stale": False,
        "sensor_status": "ok",
        "is_weight_stable": True,
        "weight_spread_g": 2.5,
        "latest_weight_g": weight_g,
        "latest_weight_kg": round(weight_g / 1000.0, 4),
    }


def test_sqlite_session_persistence_and_duplicate_prevention(tmp_path) -> None:
    db_path = tmp_path / "test.db"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    train_and_save_all(models_dir=models_dir, results_dir=results_dir)

    database.create_or_start_session(
        session_id="REAL-20261224-LUN-001",
        selected_date="2026-12-24",
        meal_type="lunch",
        menu_type="Veg Biryani",
        expected_attendance=10,
        recommended_prepared_kg=4.2,
        original_predicted_waste_kg=0.35,
        model_version="v1.0-bootstrap",
        session_status="started",
        db_path=db_path,
    )

    res = finalize_meal_session(
        session_id="REAL-20261224-LUN-001",
        snapshot=_valid_snapshot(850.0),
        actual_prepared_kg=4.0,
        actual_attendance=10,
        db_path=db_path,
        models_dir=models_dir,
    )
    row = res["finalized_session"]
    assert row["actual_waste_kg"] == pytest.approx(0.85)
    assert row["actual_consumed_kg"] == pytest.approx(3.15)
    assert row["waste_percentage"] == pytest.approx(21.25)
    assert row["original_predicted_waste_kg"] == pytest.approx(0.35)
    assert row["session_status"] == "finalized"

    # Duplicate finalization must be rejected
    with pytest.raises(ValueError, match="already finalized"):
        finalize_meal_session(
            session_id="REAL-20261224-LUN-001",
            snapshot=_valid_snapshot(850.0),
            actual_prepared_kg=4.0,
            actual_attendance=10,
            db_path=db_path,
            models_dir=models_dir,
        )

    # CSV export works and preserves records
    csv_text = database.export_finalized_sessions_csv(db_path)
    exported = pd.read_csv(io.StringIO(csv_text))
    assert len(exported) == 1
    assert exported.iloc[0]["session_id"] == "REAL-20261224-LUN-001"


def test_finalization_rejects_invalid_or_unstable_readings() -> None:
    # Disconnected
    ok, _ = validate_finalization({"connected": False}, 4.0, 10, "S1")
    assert ok is False

    # Stale
    snap_stale = _valid_snapshot(500.0)
    snap_stale["is_stale"] = True
    ok, _ = validate_finalization(snap_stale, 4.0, 10, "S1")
    assert ok is False

    # Unstable
    snap_unstable = _valid_snapshot(500.0)
    snap_unstable["is_weight_stable"] = False
    ok, _ = validate_finalization(snap_unstable, 4.0, 10, "S1")
    assert ok is False

    # Negative beyond tolerance (-10 g)
    ok, _ = validate_finalization(_valid_snapshot(-25.0), 4.0, 10, "S1")
    assert ok is False

    # Waste > actual prepared
    ok, _ = validate_finalization(_valid_snapshot(4500.0), 4.0, 10, "S1")
    assert ok is False


def test_feedback_retraining_promotion_and_rollback(tmp_path) -> None:
    db_path = tmp_path / "test.db"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    train_and_save_all(models_dir=models_dir, results_dir=results_dir)
    database.record_model_history(
        model_version="v1.0-bootstrap",
        training_timestamp="2026-12-24T00:00:00+00:00",
        model_type="bootstrap",
        training_record_count=165,
        simulated_record_count=207,
        real_record_count=0,
        validation_mae=0.1672,
        validation_rmse=0.22,
        validation_r2=0.85,
        promotion_status="active",
        db_path=db_path,
    )

    # With < 5 real sessions, candidate is NOT promoted (insufficient real data)
    res_low = retrain_candidate_models(db_path=db_path, models_dir=models_dir)
    assert res_low["promoted"] is False
    assert res_low["promotion_status"] == "retained_insufficient_real_data"

    # Add 5 finalized real sessions
    for i in range(config.MIN_REAL_VALIDATION_SAMPLES):
        sid = f"REAL-2026122{i}-LUN"
        database.create_or_start_session(
            session_id=sid,
            selected_date=f"2026-11-0{i+1}",
            meal_type="lunch",
            menu_type="Veg Biryani",
            expected_attendance=10,
            recommended_prepared_kg=4.2,
            original_predicted_waste_kg=0.3,
            model_version="v1.0-bootstrap",
            session_status="started",
            db_path=db_path,
        )
        finalize_meal_session(
            session_id=sid,
            snapshot=_valid_snapshot(350.0),
            actual_prepared_kg=4.2,
            actual_attendance=10,
            db_path=db_path,
            models_dir=models_dir,
        )

    cpp = get_feedback_cons_per_person("lunch", "Veg Biryani", db_path=db_path)
    assert cpp == pytest.approx(0.385)

    res_retrain = retrain_candidate_models(db_path=db_path, models_dir=models_dir)
    assert res_retrain["real_record_count"] == 5
    if res_retrain["promoted"]:
        rb = rollback_model("v1.0-bootstrap", db_path=db_path, models_dir=models_dir)
        assert rb["rolled_back_to"] == "v1.0-bootstrap"
