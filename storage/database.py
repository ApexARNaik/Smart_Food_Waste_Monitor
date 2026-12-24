"""Local SQLite persistence for meal sessions and model training history.

Implements Section 6 of the closed-loop upgrade:
  - meal_sessions table (planned, started, finalized)
  - model_history table (training runs, promotion status, rollback)
  - Duplicate finalization prevention and CSV export
"""

from __future__ import annotations

import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml import config


def _connect(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Create meal_sessions and model_history tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meal_sessions (
                session_id TEXT PRIMARY KEY,
                selected_date TEXT NOT NULL,
                meal_type TEXT NOT NULL,
                menu_type TEXT NOT NULL,
                expected_attendance INTEGER NOT NULL,
                actual_attendance INTEGER,
                recommended_prepared_kg REAL NOT NULL,
                actual_prepared_kg REAL,
                original_predicted_waste_kg REAL NOT NULL,
                revised_predicted_waste_kg REAL,
                actual_waste_kg REAL,
                actual_consumed_kg REAL,
                waste_percentage REAL,
                prediction_error_kg REAL,
                model_version TEXT NOT NULL,
                session_status TEXT NOT NULL,
                data_source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                finalized_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_history (
                model_version TEXT PRIMARY KEY,
                training_timestamp TEXT NOT NULL,
                model_type TEXT NOT NULL,
                training_record_count INTEGER NOT NULL,
                simulated_record_count INTEGER NOT NULL,
                real_record_count INTEGER NOT NULL,
                validation_mae REAL NOT NULL,
                validation_rmse REAL NOT NULL,
                validation_r2 REAL NOT NULL,
                promotion_status TEXT NOT NULL
            )
            """
        )
        conn.commit()


def create_or_start_session(
    session_id: str,
    selected_date: str,
    meal_type: str,
    menu_type: str,
    expected_attendance: int,
    recommended_prepared_kg: float,
    original_predicted_waste_kg: float,
    model_version: str,
    actual_prepared_kg: float | None = None,
    actual_attendance: int | None = None,
    session_status: str = "planned",
    db_path: Path = config.DB_PATH,
) -> None:
    """Insert or update a non-finalized meal session."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT session_status FROM meal_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if existing is not None:
            if existing["session_status"] == "finalized":
                raise ValueError(
                    f"Session '{session_id}' is already finalized and cannot be modified."
                )
            conn.execute(
                """
                UPDATE meal_sessions
                SET selected_date = ?, meal_type = ?, menu_type = ?,
                    expected_attendance = ?, actual_attendance = ?,
                    recommended_prepared_kg = ?, actual_prepared_kg = ?,
                    original_predicted_waste_kg = ?, model_version = ?,
                    session_status = ?
                WHERE session_id = ?
                """,
                (
                    selected_date,
                    meal_type,
                    menu_type,
                    expected_attendance,
                    actual_attendance,
                    recommended_prepared_kg,
                    actual_prepared_kg,
                    original_predicted_waste_kg,
                    model_version,
                    session_status,
                    session_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO meal_sessions (
                    session_id, selected_date, meal_type, menu_type,
                    expected_attendance, actual_attendance,
                    recommended_prepared_kg, actual_prepared_kg,
                    original_predicted_waste_kg, model_version,
                    session_status, data_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    selected_date,
                    meal_type,
                    menu_type,
                    expected_attendance,
                    actual_attendance,
                    recommended_prepared_kg,
                    actual_prepared_kg,
                    original_predicted_waste_kg,
                    model_version,
                    session_status,
                    config.DATA_SOURCE_REAL,
                    now_iso,
                ),
            )
        conn.commit()


def finalize_session_record(
    session_id: str,
    actual_attendance: int,
    actual_prepared_kg: float,
    actual_waste_kg: float,
    actual_consumed_kg: float,
    waste_percentage: float,
    revised_predicted_waste_kg: float,
    prediction_error_kg: float,
    db_path: Path = config.DB_PATH,
) -> dict[str, Any]:
    """Finalize an existing session exactly once; reject duplicate finalization."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM meal_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Session '{session_id}' does not exist.")
        if row["session_status"] == "finalized":
            raise ValueError(
                f"Session '{session_id}' is already finalized. Duplicate finalization rejected."
            )

        conn.execute(
            """
            UPDATE meal_sessions
            SET actual_attendance = ?,
                actual_prepared_kg = ?,
                actual_waste_kg = ?,
                actual_consumed_kg = ?,
                waste_percentage = ?,
                revised_predicted_waste_kg = ?,
                prediction_error_kg = ?,
                session_status = 'finalized',
                finalized_at = ?
            WHERE session_id = ?
            """,
            (
                int(actual_attendance),
                round(float(actual_prepared_kg), 3),
                round(float(actual_waste_kg), 3),
                round(float(actual_consumed_kg), 3),
                round(float(waste_percentage), 2),
                round(float(revised_predicted_waste_kg), 3),
                round(float(prediction_error_kg), 3),
                now_iso,
                session_id,
            ),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM meal_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(updated)


def get_session(session_id: str, db_path: Path = config.DB_PATH) -> dict[str, Any] | None:
    """Fetch a single meal session by ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM meal_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_finalized_sessions(db_path: Path = config.DB_PATH) -> pd.DataFrame:
    """Return all finalized real meal sessions ordered chronologically."""
    init_db(db_path)
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT * FROM meal_sessions
            WHERE session_status = 'finalized'
            ORDER BY selected_date ASC, finalized_at ASC
            """,
            conn,
        )
    return df


def get_all_sessions(db_path: Path = config.DB_PATH) -> pd.DataFrame:
    """Return all meal sessions (planned, started, finalized)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM meal_sessions ORDER BY created_at DESC",
            conn,
        )


def export_finalized_sessions_csv(db_path: Path = config.DB_PATH) -> str:
    """Export finalized real meal sessions as CSV text."""
    df = get_finalized_sessions(db_path)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def record_model_history(
    model_version: str,
    training_timestamp: str,
    model_type: str,
    training_record_count: int,
    simulated_record_count: int,
    real_record_count: int,
    validation_mae: float,
    validation_rmse: float,
    validation_r2: float,
    promotion_status: str,
    db_path: Path = config.DB_PATH,
) -> None:
    """Record a model training run in model_history (prevents duplicate version)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if promotion_status == "active":
            conn.execute(
                "UPDATE model_history SET promotion_status = 'archived' "
                "WHERE promotion_status = 'active'"
            )
        conn.execute(
            """
            INSERT OR REPLACE INTO model_history (
                model_version, training_timestamp, model_type,
                training_record_count, simulated_record_count, real_record_count,
                validation_mae, validation_rmse, validation_r2, promotion_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_version,
                training_timestamp,
                model_type,
                int(training_record_count),
                int(simulated_record_count),
                int(real_record_count),
                round(float(validation_mae), 4),
                round(float(validation_rmse), 4),
                round(float(validation_r2), 4),
                promotion_status,
            ),
        )
        conn.commit()


def get_model_history(db_path: Path = config.DB_PATH) -> pd.DataFrame:
    """Return model training history ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_history ORDER BY training_timestamp DESC",
            conn,
        )


def set_active_model_version(
    model_version: str,
    db_path: Path = config.DB_PATH,
) -> None:
    """Mark a specific model_version as active (used for rollback)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT model_version FROM model_history WHERE model_version = ?",
            (model_version,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Model version '{model_version}' not found in model_history.")
        conn.execute(
            "UPDATE model_history SET promotion_status = 'rolled_back' "
            "WHERE promotion_status = 'active'"
        )
        conn.execute(
            "UPDATE model_history SET promotion_status = 'active' "
            "WHERE model_version = ?",
            (model_version,),
        )
        conn.commit()
