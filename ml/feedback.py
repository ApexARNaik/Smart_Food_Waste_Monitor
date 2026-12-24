"""Closed-loop meal session finalization, immediate feedback, and model retraining.

Implements Sections 4 and 5 of the closed-loop upgrade:
  - Strict finalization validation (hardware connected, fresh, stable, valid bounds)
  - Grams-to-kilograms conversion exactly once
  - Immediate smoothed feedback adjustment (Mechanism A)
  - Periodic/manual candidate retraining, promotion, and rollback (Mechanism B)
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml import config
from ml.features import (
    CONSUMPTION_FEATURES,
    CONSUMPTION_NUMERIC_FEATURES,
    CONSUMPTION_TARGET,
    WASTE_FEATURES,
    WASTE_NUMERIC_FEATURES,
    WASTE_TARGET,
    build_causal_features,
)
from ml.train_predict import (
    _fit_and_select_pipeline,
    load_dataset,
    load_trained_models,
    predict_waste_for_prepared,
    recommend_preparation,
    split_chronological,
)
from storage import database


def validate_finalization(
    snapshot: dict[str, Any],
    actual_prepared_kg: float | None,
    actual_attendance: int | None,
    session_id: str | None,
) -> tuple[bool, str | None]:
    """Validate hardware telemetry and meal inputs before finalizing a session."""
    if not session_id:
        return False, "No active meal session selected. Plan and start a meal first."
    if not snapshot.get("connected"):
        return False, "Cannot finalize: hardware is disconnected."
    if snapshot.get("is_stale") or snapshot.get("sensor_status") == "stale":
        return False, "Cannot finalize: sensor readings are stale."
    if snapshot.get("sensor_status") != "ok":
        return False, f"Cannot finalize: sensor status is '{snapshot.get('sensor_status')}'."
    if not snapshot.get("is_weight_stable"):
        spread = snapshot.get("weight_spread_g")
        return False, (
            f"Cannot finalize: weight is unstable (spread={spread} g; "
            f"need <= {config.STABILITY_TOLERANCE_G} g across {config.STABILITY_WINDOW_SAMPLES} readings)."
        )

    weight_g = snapshot.get("latest_weight_g")
    if weight_g is None or not np.isfinite(float(weight_g)):
        return False, "Cannot finalize: invalid sensor weight reading."
    if float(weight_g) < config.NEGATIVE_TOLERANCE_G:
        return False, (
            f"Cannot finalize: measured weight ({float(weight_g):.1f} g) is negative "
            f"beyond tolerance ({config.NEGATIVE_TOLERANCE_G} g). Re-tare the empty bin."
        )

    if actual_prepared_kg is None or actual_prepared_kg <= 0:
        return False, "Cannot finalize: actual prepared quantity must be greater than 0 kg."
    if actual_attendance is None or actual_attendance <= 0:
        return False, "Cannot finalize: actual attendance must be greater than 0."

    measured_kg = max(0.0, float(weight_g)) / 1000.0
    if measured_kg > float(actual_prepared_kg):
        return False, (
            f"Cannot finalize: measured waste ({measured_kg:.3f} kg) exceeds "
            f"actual prepared food ({float(actual_prepared_kg):.3f} kg)."
        )

    return True, None


def get_feedback_cons_per_person(
    meal_type: str,
    menu_type: str | None = None,
    db_path: Path = config.DB_PATH,
) -> float | None:
    """Compute recent real consumption-per-person for comparable completed meals."""
    df = database.get_finalized_sessions(db_path)
    if df.empty:
        return None

    comparable = df[df["meal_type"] == meal_type]
    if menu_type is not None:
        same_menu = comparable[comparable["menu_type"] == menu_type]
        if not same_menu.empty:
            comparable = same_menu

    if comparable.empty:
        return None

    recent = comparable.tail(5)
    cpp = recent["actual_consumed_kg"] / recent["actual_attendance"].clip(lower=1)
    return float(cpp.mean())


def finalize_meal_session(
    session_id: str,
    snapshot: dict[str, Any],
    actual_prepared_kg: float,
    actual_attendance: int,
    db_path: Path = config.DB_PATH,
    models_dir: Path = config.MODELS_DIR,
    csv_path: Path = config.SIMULATED_DATASET_PATH,
) -> dict[str, Any]:
    """Finalize a meal session once, record feedback, and compute updated recommendation."""
    is_valid, err_msg = validate_finalization(
        snapshot=snapshot,
        actual_prepared_kg=actual_prepared_kg,
        actual_attendance=actual_attendance,
        session_id=session_id,
    )
    if not is_valid:
        raise ValueError(err_msg)

    session = database.get_session(session_id, db_path=db_path)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")

    # Convert serial grams to kilograms exactly once
    raw_weight_g = float(snapshot["latest_weight_g"])
    actual_waste_kg = round(max(0.0, raw_weight_g) / 1000.0, 3)
    actual_consumed_kg = round(float(actual_prepared_kg) - actual_waste_kg, 3)
    waste_percentage = round((actual_waste_kg / float(actual_prepared_kg)) * 100.0, 2)

    cons_model, waste_model, registry = load_trained_models(models_dir)
    history_df = build_combined_training_dataframe(csv_path=csv_path, db_path=db_path)

    # Revised forecast using actual prepared quantity and actual attendance
    revised_pred_waste_kg = predict_waste_for_prepared(
        waste_model=waste_model,
        history_df=history_df,
        selected_date=str(session["selected_date"]),
        meal_type=str(session["meal_type"]),
        menu_type=str(session["menu_type"]),
        number_of_people=int(actual_attendance),
        proposed_prepared_kg=float(actual_prepared_kg),
    )
    prediction_error_kg = round(abs(revised_pred_waste_kg - actual_waste_kg), 3)

    finalized_row = database.finalize_session_record(
        session_id=session_id,
        actual_attendance=int(actual_attendance),
        actual_prepared_kg=float(actual_prepared_kg),
        actual_waste_kg=actual_waste_kg,
        actual_consumed_kg=actual_consumed_kg,
        waste_percentage=waste_percentage,
        revised_predicted_waste_kg=revised_pred_waste_kg,
        prediction_error_kg=prediction_error_kg,
        db_path=db_path,
    )

    # Immediate feedback-adjusted recommendation for a comparable future meal
    feedback_cpp = get_feedback_cons_per_person(
        meal_type=str(session["meal_type"]),
        menu_type=str(session["menu_type"]),
        db_path=db_path,
    )
    updated_rec = recommend_preparation(
        selected_date=str(session["selected_date"]),
        meal_type=str(session["meal_type"]),
        menu_type=str(session["menu_type"]),
        number_of_people=int(actual_attendance),
        history_df=build_combined_training_dataframe(csv_path=csv_path, db_path=db_path),
        cons_model=cons_model,
        waste_model=waste_model,
        registry=registry,
        feedback_cons_per_person_override=feedback_cpp,
    )

    real_count = len(database.get_finalized_sessions(db_path))
    retrain_due = real_count > 0 and (real_count % config.AUTO_RETRAIN_INTERVAL_SESSIONS == 0)

    return {
        "finalized_session": finalized_row,
        "updated_recommendation": updated_rec,
        "real_record_count": real_count,
        "retrain_due": retrain_due,
        "outside_prediction_range": actual_waste_kg > config.MAX_PREDICTED_WASTE_KG,
    }


def build_combined_training_dataframe(
    csv_path: Path = config.SIMULATED_DATASET_PATH,
    db_path: Path = config.DB_PATH,
) -> pd.DataFrame:
    """Combine simulated bootstrap dataset with finalized real meal sessions."""
    sim_df = load_dataset(csv_path)
    real_df = database.get_finalized_sessions(db_path)
    if real_df.empty:
        return sim_df

    real_formatted = pd.DataFrame(
        {
            "session_id": real_df["session_id"],
            "date": real_df["selected_date"],
            "day_of_week": pd.to_datetime(real_df["selected_date"]).dt.day_name(),
            "meal_type": real_df["meal_type"],
            "menu_type": real_df["menu_type"],
            "number_of_people": real_df["actual_attendance"].astype(int),
            "food_prepared_kg": real_df["actual_prepared_kg"].astype(float),
            "food_consumed_kg": real_df["actual_consumed_kg"].astype(float),
            "food_wasted_kg": real_df["actual_waste_kg"].astype(float),
            "waste_percentage": real_df["waste_percentage"].astype(float),
            "data_source": config.DATA_SOURCE_REAL,
        }
    )

    combined = pd.concat([sim_df, real_formatted], ignore_index=True)
    combined = combined.drop_duplicates(subset=["session_id"], keep="last").reset_index(drop=True)
    return combined


def _backup_active_models(models_dir: Path, version: str) -> None:
    """Save a backup copy of the current models and registry for rollback."""
    backup_dir = models_dir / "backups" / version
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        config.CONSUMPTION_MODEL_PATH.name,
        config.WASTE_MODEL_PATH.name,
        config.MODEL_REGISTRY_PATH.name,
    ):
        src = models_dir / fname
        if src.exists():
            shutil.copy2(src, backup_dir / fname)


def retrain_candidate_models(
    csv_path: Path = config.SIMULATED_DATASET_PATH,
    db_path: Path = config.DB_PATH,
    models_dir: Path = config.MODELS_DIR,
    real_sample_weight: float = config.REAL_SAMPLE_BASE_WEIGHT,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Retrain candidate models on simulated + real data, evaluate, and promote or retain."""
    _, _, prev_registry = load_trained_models(models_dir)
    prev_version = str(prev_registry["model_version"])
    prev_val_mae = float(prev_registry["waste_model"]["val_mae_kg"])

    combined_df = build_combined_training_dataframe(csv_path=csv_path, db_path=db_path)
    real_count = int((combined_df["data_source"] == config.DATA_SOURCE_REAL).sum())
    sim_count = int((combined_df["data_source"] == config.DATA_SOURCE_SIMULATED).sum())

    featured_df = build_causal_features(combined_df)
    _, train_df, val_df, test_df = split_chronological(featured_df)

    # Weight real finalized records higher when training candidate pipelines
    weights = np.where(
        train_df["data_source"].to_numpy() == config.DATA_SOURCE_REAL,
        float(real_sample_weight),
        1.0,
    )

    _, cons_cand, cons_best_name, cons_extra = _fit_and_select_pipeline(
        target_kind="consumption",
        feature_cols=CONSUMPTION_FEATURES,
        numeric_cols=CONSUMPTION_NUMERIC_FEATURES,
        target_col=CONSUMPTION_TARGET,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        sample_weight=weights,
        seed=seed,
    )

    _, waste_cand, waste_best_name, waste_extra = _fit_and_select_pipeline(
        target_kind="waste",
        feature_cols=WASTE_FEATURES,
        numeric_cols=WASTE_NUMERIC_FEATURES,
        target_col=WASTE_TARGET,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        sample_weight=weights,
        seed=seed,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    new_version = f"v{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    cand_val_mae = float(waste_extra["best_val_mae"])

    # Promotion criteria:
    # 1. If insufficient real validation data (< MIN_REAL_VALIDATION_SAMPLES), do NOT claim
    #    real-world improvement; retain previous working model unless no real data is needed.
    # 2. If enough real data exists, promote only if candidate val MAE <= prev_val_mae * 1.02.
    if real_count < config.MIN_REAL_VALIDATION_SAMPLES:
        promotion_status = "retained_insufficient_real_data"
        message = (
            f"Retrained candidate {new_version} on {sim_count} simulated + {real_count} real records, "
            f"but real-world performance is not yet established (< {config.MIN_REAL_VALIDATION_SAMPLES} "
            f"real samples). Retained active model {prev_version}."
        )
        promoted = False
    elif cand_val_mae <= prev_val_mae * 1.02:
        promotion_status = "active"
        promoted = True
        message = (
            f"Promoted {new_version} (validation waste MAE {cand_val_mae:.4f} kg vs "
            f"previous {prev_val_mae:.4f} kg)."
        )
    else:
        promotion_status = "retained_previous"
        promoted = False
        message = (
            f"Candidate {new_version} validation MAE ({cand_val_mae:.4f} kg) did not improve over "
            f"{prev_version} ({prev_val_mae:.4f} kg). Retained previous model."
        )

    database.record_model_history(
        model_version=new_version,
        training_timestamp=now_iso,
        model_type=f"{cons_best_name} + {waste_best_name}",
        training_record_count=len(train_df),
        simulated_record_count=sim_count,
        real_record_count=real_count,
        validation_mae=cand_val_mae,
        validation_rmse=float(waste_extra["best_val_rmse"]),
        validation_r2=float(waste_extra["best_val_r2"]),
        promotion_status=promotion_status,
        db_path=db_path,
    )

    if promoted:
        _backup_active_models(models_dir, prev_version)
        joblib.dump(cons_cand, models_dir / config.CONSUMPTION_MODEL_PATH.name)
        joblib.dump(waste_cand, models_dir / config.WASTE_MODEL_PATH.name)
        new_registry = {
            "model_version": new_version,
            "training_timestamp": now_iso,
            "simulated_record_count": sim_count,
            "real_record_count": real_count,
            "consumption_model": {
                "best_name": cons_best_name,
                "val_mae_kg": cons_extra["best_val_mae"],
                "val_rmse_kg": cons_extra["best_val_rmse"],
                "val_r2": cons_extra["best_val_r2"],
            },
            "waste_model": {
                "best_name": waste_best_name,
                "val_mae_kg": waste_extra["best_val_mae"],
                "val_rmse_kg": waste_extra["best_val_rmse"],
                "val_r2": waste_extra["best_val_r2"],
            },
            "max_predicted_waste_kg": config.MAX_PREDICTED_WASTE_KG,
            "data_source": "hybrid" if real_count > 0 else config.DATA_SOURCE_SIMULATED,
        }
        with open(models_dir / config.MODEL_REGISTRY_PATH.name, "w", encoding="utf-8") as f:
            json.dump(new_registry, f, indent=2)

    return {
        "candidate_version": new_version,
        "active_version": new_version if promoted else prev_version,
        "promoted": promoted,
        "promotion_status": promotion_status,
        "message": message,
        "candidate_val_mae": cand_val_mae,
        "previous_val_mae": prev_val_mae,
        "real_record_count": real_count,
    }


def rollback_model(
    target_version: str,
    db_path: Path = config.DB_PATH,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Roll back serialized models and active status to a backed-up version."""
    backup_dir = models_dir / "backups" / target_version
    if not backup_dir.exists():
        raise FileNotFoundError(
            f"No backup found for model version '{target_version}' at {backup_dir}."
        )

    for fname in (
        config.CONSUMPTION_MODEL_PATH.name,
        config.WASTE_MODEL_PATH.name,
        config.MODEL_REGISTRY_PATH.name,
    ):
        src = backup_dir / fname
        if src.exists():
            shutil.copy2(src, models_dir / fname)

    database.set_active_model_version(target_version, db_path=db_path)
    return {"rolled_back_to": target_version}
