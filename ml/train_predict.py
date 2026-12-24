"""Dual-model training, evaluation, serialization, and recommendation engine.

Implements:
  - Model A: Food consumption prediction (kg)
  - Model B: Food waste prediction (kg), constrained to [0, min(2.5, prepared_kg)]
  - Chronological train / validation / untouched test splits
  - Model selection on validation MAE (RMSE tie-breaker)
  - Joblib serialization for fast startup inference without retraining
  - Food preparation recommendation engine with 5% safety buffer & OOD guardrails
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

try:
    from ml import config
    from ml.features import (
        CONSUMPTION_FEATURES,
        CONSUMPTION_NUMERIC_FEATURES,
        CONSUMPTION_TARGET,
        WASTE_FEATURES,
        WASTE_NUMERIC_FEATURES,
        WASTE_TARGET,
        build_causal_features,
        build_inference_feature_row,
        create_preprocessor,
    )
    from ml.generate_dataset import validate_dataset
except ImportError:  # pragma: no cover - fallback when run directly
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml import config
    from ml.features import (
        CONSUMPTION_FEATURES,
        CONSUMPTION_NUMERIC_FEATURES,
        CONSUMPTION_TARGET,
        WASTE_FEATURES,
        WASTE_NUMERIC_FEATURES,
        WASTE_TARGET,
        build_causal_features,
        build_inference_feature_row,
        create_preprocessor,
    )
    from ml.generate_dataset import validate_dataset


class MealMeanBaseline(BaseEstimator, RegressorMixin):
    """Baseline predicting the training-set mean target per meal_type."""

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None):
        tmp = pd.DataFrame({"meal_type": X["meal_type"].values, "y": np.asarray(y, dtype=float)})
        self.meal_means_ = tmp.groupby("meal_type")["y"].mean().to_dict()
        self.global_mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.meal_means_.get(m, self.global_mean_) for m in X["meal_type"]],
            dtype=float,
        )


class ConsumptionPerPersonBaseline(BaseEstimator, RegressorMixin):
    """Baseline using historical consumption per person from the training set."""

    def __init__(self, target_kind: str = "consumption") -> None:
        self.target_kind = target_kind

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None):
        # Compute training consumption-per-person by meal_type using hist_mean_cons_per_person_kg
        tmp = pd.DataFrame(
            {
                "meal_type": X["meal_type"].values,
                "cpp": X["hist_mean_cons_per_person_kg"].values
                if "hist_mean_cons_per_person_kg" in X.columns
                else X["meal_type"].map(config.PORTION_SIZE_KG).values,
            }
        )
        self.cpp_by_meal_ = tmp.groupby("meal_type")["cpp"].mean().to_dict()
        self.global_cpp_ = float(np.mean(tmp["cpp"]))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        people = X["number_of_people"].to_numpy(dtype=float)
        cpp = np.array(
            [self.cpp_by_meal_.get(m, self.global_cpp_) for m in X["meal_type"]],
            dtype=float,
        )
        est_cons = people * cpp
        if self.target_kind == "consumption":
            return np.maximum(0.0, est_cons)
        prepared = X["food_prepared_kg"].to_numpy(dtype=float)
        return np.maximum(0.0, prepared - est_cons)


def load_dataset(csv_path: Path = config.SIMULATED_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the small-scale simulated dataset."""
    df = pd.read_csv(csv_path)
    validate_dataset(df, expected_days=None)
    return df


def split_chronological(
    featured_df: pd.DataFrame,
    warmup_rows: int = config.WARMUP_ROWS,
    train_ratio: float = 0.66,
    val_ratio: float = 0.17,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split featured data chronologically into warmup, train, validation, and test."""
    if len(featured_df) <= warmup_rows + 15:
        raise ValueError("Dataset is too small for chronological train/val/test splitting.")

    warmup_df = featured_df.iloc[:warmup_rows].copy()
    usable = featured_df.iloc[warmup_rows:].copy()
    n_usable = len(usable)

    if n_usable == (config.TRAIN_ROWS + config.VAL_ROWS + config.TEST_ROWS):
        n_train = config.TRAIN_ROWS
        n_val = config.VAL_ROWS
    else:
        n_train = max(10, int(round(n_usable * train_ratio)))
        n_val = max(5, int(round(n_usable * val_ratio)))
        if n_train + n_val >= n_usable:
            n_val = max(1, (n_usable - n_train) // 2)

    train_df = usable.iloc[:n_train].copy()
    val_df = usable.iloc[n_train : n_train + n_val].copy()
    test_df = usable.iloc[n_train + n_val :].copy()

    return warmup_df, train_df, val_df, test_df


def bound_waste_prediction(
    predicted_waste: np.ndarray | float,
    proposed_prepared_kg: np.ndarray | float,
    max_waste_kg: float = config.MAX_PREDICTED_WASTE_KG,
) -> np.ndarray | float:
    """Constrain waste predictions to [0, min(MAX_PREDICTED_WASTE_KG, proposed_prepared_kg)]."""
    upper = np.minimum(max_waste_kg, np.maximum(0.0, proposed_prepared_kg))
    return np.clip(predicted_waste, 0.0, upper)


def count_unconstrained_violations(
    raw_predictions: np.ndarray,
    proposed_prepared_kg: np.ndarray,
    max_waste_kg: float = config.MAX_PREDICTED_WASTE_KG,
) -> tuple[int, float]:
    """Measure how often unconstrained waste predictions exceed valid bounds."""
    upper = np.minimum(max_waste_kg, np.maximum(0.0, proposed_prepared_kg))
    violations = (raw_predictions < 0.0) | (raw_predictions > upper)
    count = int(np.sum(violations))
    pct = float((count / len(raw_predictions)) * 100.0) if len(raw_predictions) > 0 else 0.0
    return count, round(pct, 2)


def _build_candidate_models(
    target_kind: str,
    numeric_features: tuple[str, ...],
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Build all six candidate estimators for comparison."""
    return {
        "Historical mean baseline": MealMeanBaseline(),
        "Consumption-per-person baseline": ConsumptionPerPersonBaseline(target_kind=target_kind),
        "Linear Regression": Pipeline(
            [
                ("preprocessor", create_preprocessor(numeric_features)),
                ("regressor", LinearRegression()),
            ]
        ),
        "Ridge Regression": Pipeline(
            [
                ("preprocessor", create_preprocessor(numeric_features)),
                ("regressor", Ridge(alpha=1.0, random_state=seed)),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("preprocessor", create_preprocessor(numeric_features)),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=8,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Gradient Boosting Regressor": Pipeline(
            [
                ("preprocessor", create_preprocessor(numeric_features)),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=150,
                        learning_rate=0.06,
                        max_depth=3,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R2."""
    return {
        "mae_kg": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_kg": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _fit_and_select_pipeline(
    target_kind: str,
    feature_cols: tuple[str, ...],
    numeric_cols: tuple[str, ...],
    target_col: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, Any, str, dict[str, Any]]:
    """Train all 6 candidates on train_df, select best on val_df, evaluate on test_df."""
    X_train = train_df[list(feature_cols)]
    y_train = train_df[target_col].to_numpy(dtype=float)

    X_val = val_df[list(feature_cols)]
    y_val = val_df[target_col].to_numpy(dtype=float)

    X_test = test_df[list(feature_cols)]
    y_test = test_df[target_col].to_numpy(dtype=float)

    candidates = _build_candidate_models(target_kind, numeric_cols, seed=seed)
    metrics_rows: list[dict[str, Any]] = []
    fitted_map: dict[str, Any] = {}

    for name, model in candidates.items():
        if sample_weight is not None and isinstance(model, Pipeline):
            model.fit(X_train, y_train, regressor__sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)
        fitted_map[name] = model

        raw_val = model.predict(X_val)
        raw_test = model.predict(X_test)

        if target_kind == "waste":
            val_prep = val_df["food_prepared_kg"].to_numpy(dtype=float)
            test_prep = test_df["food_prepared_kg"].to_numpy(dtype=float)
            val_viol_cnt, val_viol_pct = count_unconstrained_violations(raw_val, val_prep)
            test_viol_cnt, test_viol_pct = count_unconstrained_violations(raw_test, test_prep)
            pred_val = bound_waste_prediction(raw_val, val_prep)
            pred_test = bound_waste_prediction(raw_test, test_prep)
        else:
            val_viol_cnt, val_viol_pct = 0, 0.0
            test_viol_cnt, test_viol_pct = 0, 0.0
            pred_val = np.maximum(0.0, raw_val)
            pred_test = np.maximum(0.0, raw_test)

        val_m = _evaluate_predictions(y_val, pred_val)
        test_m = _evaluate_predictions(y_test, pred_test)

        metrics_rows.append(
            {
                "model": name,
                "val_mae_kg": val_m["mae_kg"],
                "val_rmse_kg": val_m["rmse_kg"],
                "val_r2": val_m["r2"],
                "test_mae_kg": test_m["mae_kg"],
                "test_rmse_kg": test_m["rmse_kg"],
                "test_r2": test_m["r2"],
                "val_bound_violations": val_viol_cnt,
                "val_bound_violation_pct": val_viol_pct,
                "test_bound_violations": test_viol_cnt,
                "test_bound_violation_pct": test_viol_pct,
                "data_source": config.DATA_SOURCE_SIMULATED,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    best_row = metrics_df.sort_values(
        by=["val_mae_kg", "val_rmse_kg"], ascending=[True, True]
    ).iloc[0]
    best_name = str(best_row["model"])
    best_model = fitted_map[best_name]

    # Attach best model test predictions for reporting
    raw_best_test = best_model.predict(X_test)
    if target_kind == "waste":
        bounded_test = bound_waste_prediction(
            raw_best_test, test_df["food_prepared_kg"].to_numpy(dtype=float)
        )
    else:
        bounded_test = np.maximum(0.0, raw_best_test)

    extra = {
        "best_val_mae": float(best_row["val_mae_kg"]),
        "best_val_rmse": float(best_row["val_rmse_kg"]),
        "best_val_r2": float(best_row["val_r2"]),
        "best_test_mae": float(best_row["test_mae_kg"]),
        "best_test_rmse": float(best_row["test_rmse_kg"]),
        "best_test_r2": float(best_row["test_r2"]),
        "test_predictions": np.round(bounded_test, 3),
    }
    return metrics_df, best_model, best_name, extra


def _save_mae_chart(
    cons_metrics: pd.DataFrame,
    waste_metrics: pd.DataFrame,
    chart_path: Path = config.MAE_CHART_PATH,
) -> Path:
    """Save side-by-side MAE comparison chart for Consumption & Waste models."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="#FFFFFF")

    for ax, df_m, title in (
        (axes[0], cons_metrics, "Model A: Consumption MAE (kg, Simulated Test)"),
        (axes[1], waste_metrics, "Model B: Waste MAE (kg, Simulated Test)"),
    ):
        ax.set_facecolor("#FFFFFF")
        best_idx = int(df_m["val_mae_kg"].idxmin())
        colors = ["#059669" if idx == best_idx else "#94A3B8" for idx in df_m.index]
        short = [
            m.replace(" baseline", "")
            .replace(" Regressor", "")
            .replace("Regression", "Reg.")
            for m in df_m["model"]
        ]
        bars = ax.bar(short, df_m["test_mae_kg"], color=colors, width=0.55)
        ax.set_title(title, fontsize=10, fontweight="bold", color="#0F172A")
        ax.set_ylabel("Test MAE (kg)", fontsize=9, color="#334155")
        ax.set_ylim(0, max(df_m["test_mae_kg"]) * 1.25)
        ax.grid(axis="y", linestyle="--", color="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        for bar, val in zip(bars, df_m["test_mae_kg"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(df_m["test_mae_kg"]) * 0.025,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def train_and_save_all(
    csv_path: Path = config.SIMULATED_DATASET_PATH,
    models_dir: Path = config.MODELS_DIR,
    results_dir: Path = config.RESULTS_DIR,
    seed: int = config.RANDOM_SEED,
    model_version: str = "v1.0-bootstrap",
) -> dict[str, Any]:
    """Train both Model A & Model B, evaluate on untouched test set, and serialize."""
    df = load_dataset(csv_path)
    featured_df = build_causal_features(df)
    warmup_df, train_df, val_df, test_df = split_chronological(featured_df)

    cons_metrics, cons_model, cons_best_name, cons_extra = _fit_and_select_pipeline(
        target_kind="consumption",
        feature_cols=CONSUMPTION_FEATURES,
        numeric_cols=CONSUMPTION_NUMERIC_FEATURES,
        target_col=CONSUMPTION_TARGET,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        seed=seed,
    )

    waste_metrics, waste_model, waste_best_name, waste_extra = _fit_and_select_pipeline(
        target_kind="waste",
        feature_cols=WASTE_FEATURES,
        numeric_cols=WASTE_NUMERIC_FEATURES,
        target_col=WASTE_TARGET,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        seed=seed,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cons_path = models_dir / config.CONSUMPTION_MODEL_PATH.name
    waste_path = models_dir / config.WASTE_MODEL_PATH.name
    registry_path = models_dir / config.MODEL_REGISTRY_PATH.name

    joblib.dump(cons_model, cons_path)
    joblib.dump(waste_model, waste_path)

    cons_metrics.to_csv(results_dir / config.CONSUMPTION_METRICS_CSV.name, index=False)
    waste_metrics.to_csv(results_dir / config.WASTE_METRICS_CSV.name, index=False)

    test_preds_df = test_df[
        [
            "session_id",
            "date",
            "day_of_week",
            "meal_type",
            "menu_type",
            "number_of_people",
            "food_prepared_kg",
            "food_consumed_kg",
            "food_wasted_kg",
            "data_source",
        ]
    ].copy()
    test_preds_df["pred_consumed_kg"] = cons_extra["test_predictions"]
    test_preds_df["pred_wasted_kg"] = waste_extra["test_predictions"]
    test_preds_df.to_csv(results_dir / config.TEST_PREDICTIONS_CSV.name, index=False)

    chart_path = _save_mae_chart(
        cons_metrics, waste_metrics, results_dir / config.MAE_CHART_PATH.name
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    registry = {
        "model_version": model_version,
        "training_timestamp": trained_at,
        "simulated_record_count": len(train_df) + len(val_df),
        "real_record_count": 0,
        "split_counts": {
            "warmup": len(warmup_df),
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "consumption_model": {
            "best_name": cons_best_name,
            "val_mae_kg": cons_extra["best_val_mae"],
            "val_rmse_kg": cons_extra["best_val_rmse"],
            "val_r2": cons_extra["best_val_r2"],
            "test_mae_kg": cons_extra["best_test_mae"],
            "test_rmse_kg": cons_extra["test_rmse_kg"] if "test_rmse_kg" in cons_extra else cons_extra["best_test_rmse"],
            "test_r2": cons_extra["best_test_r2"],
            "artifact_path": str(cons_path),
        },
        "waste_model": {
            "best_name": waste_best_name,
            "val_mae_kg": waste_extra["best_val_mae"],
            "val_rmse_kg": waste_extra["best_val_rmse"],
            "val_r2": waste_extra["best_val_r2"],
            "test_mae_kg": waste_extra["best_test_mae"],
            "test_rmse_kg": waste_extra["best_test_rmse"],
            "test_r2": waste_extra["best_test_r2"],
            "artifact_path": str(waste_path),
        },
        "max_predicted_waste_kg": config.MAX_PREDICTED_WASTE_KG,
        "data_source": config.DATA_SOURCE_SIMULATED,
    }
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    return {
        "registry": registry,
        "consumption_metrics": cons_metrics,
        "waste_metrics": waste_metrics,
        "test_predictions": test_preds_df,
        "chart_path": chart_path,
    }


def load_trained_models(
    models_dir: Path = config.MODELS_DIR,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load serialized consumption and waste pipelines + registry without retraining."""
    cons_path = models_dir / config.CONSUMPTION_MODEL_PATH.name
    waste_path = models_dir / config.WASTE_MODEL_PATH.name
    registry_path = models_dir / config.MODEL_REGISTRY_PATH.name

    if not cons_path.exists() or not waste_path.exists() or not registry_path.exists():
        raise FileNotFoundError(
            "Serialized models not found. Run `python ml/train_predict.py` first."
        )

    cons_model = joblib.load(cons_path)
    waste_model = joblib.load(waste_path)
    with open(registry_path, encoding="utf-8") as f:
        registry = json.load(f)
    return cons_model, waste_model, registry


def check_attendance_ood(number_of_people: int) -> tuple[bool, str | None]:
    """Flag unrealistic or out-of-distribution attendance inputs."""
    if number_of_people < config.OOD_MIN_ATTENDANCE:
        return True, f"Attendance ({number_of_people}) must be at least {config.OOD_MIN_ATTENDANCE}."
    if number_of_people > config.OOD_MAX_ATTENDANCE:
        return True, (
            f"Attendance ({number_of_people}) exceeds the supported prototype range "
            f"({config.OOD_MIN_ATTENDANCE}–{config.OOD_MAX_ATTENDANCE} people). "
            "Prediction may be unreliable."
        )
    return False, None


def predict_waste_for_prepared(
    waste_model: Any,
    history_df: pd.DataFrame | None,
    selected_date: str,
    meal_type: str,
    menu_type: str,
    number_of_people: int,
    proposed_prepared_kg: float,
) -> float:
    """Predict bounded waste (kg) for a given planned/actual preparation quantity."""
    feat = build_inference_feature_row(
        history_df=history_df,
        selected_date=selected_date,
        meal_type=meal_type,
        menu_type=menu_type,
        number_of_people=number_of_people,
        proposed_prepared_kg=proposed_prepared_kg,
    )
    raw = float(waste_model.predict(feat[list(WASTE_FEATURES)])[0])
    return round(float(bound_waste_prediction(raw, proposed_prepared_kg)), 3)


def recommend_preparation(
    selected_date: str,
    meal_type: str,
    menu_type: str,
    number_of_people: int,
    safety_buffer_pct: float = config.DEFAULT_SAFETY_BUFFER_PCT,
    history_df: pd.DataFrame | None = None,
    cons_model: Any | None = None,
    waste_model: Any | None = None,
    registry: dict[str, Any] | None = None,
    feedback_cons_per_person_override: float | None = None,
) -> dict[str, Any]:
    """Generate a meal preparation recommendation using serialized Model A & Model B."""
    if cons_model is None or waste_model is None or registry is None:
        cons_model, waste_model, registry = load_trained_models()

    if history_df is None and config.SIMULATED_DATASET_PATH.exists():
        history_df = load_dataset(config.SIMULATED_DATASET_PATH)

    is_ood, ood_warning = check_attendance_ood(number_of_people)

    feat_cons = build_inference_feature_row(
        history_df=history_df,
        selected_date=selected_date,
        meal_type=meal_type,
        menu_type=menu_type,
        number_of_people=number_of_people,
        proposed_prepared_kg=0.0,
    )
    raw_cons = float(cons_model.predict(feat_cons[list(CONSUMPTION_FEATURES)])[0])
    predicted_consumption_kg = max(0.05, raw_cons)

    # Apply smoothed immediate real-world feedback adjustment if provided
    if feedback_cons_per_person_override is not None and feedback_cons_per_person_override > 0:
        alpha = config.FEEDBACK_SMOOTHING_ALPHA
        model_cpp = predicted_consumption_kg / max(1, number_of_people)
        blended_cpp = (1.0 - alpha) * model_cpp + alpha * feedback_cons_per_person_override
        predicted_consumption_kg = max(0.05, blended_cpp * number_of_people)

    predicted_consumption_kg = round(predicted_consumption_kg, 3)
    recommended_food_kg = round(predicted_consumption_kg * (1.0 + safety_buffer_pct), 3)
    recommended_per_person_kg = round(recommended_food_kg / max(1, number_of_people), 3)

    expected_waste_kg = predict_waste_for_prepared(
        waste_model=waste_model,
        history_df=history_df,
        selected_date=selected_date,
        meal_type=meal_type,
        menu_type=menu_type,
        number_of_people=number_of_people,
        proposed_prepared_kg=recommended_food_kg,
    )
    expected_waste_pct = (
        round((expected_waste_kg / recommended_food_kg) * 100.0, 2)
        if recommended_food_kg > 0
        else 0.0
    )

    return {
        "selected_date": str(selected_date),
        "meal_type": meal_type,
        "menu_type": menu_type,
        "number_of_people": int(number_of_people),
        "safety_buffer_pct": round(safety_buffer_pct * 100.0, 1),
        "predicted_consumption_kg": predicted_consumption_kg,
        "recommended_food_kg": recommended_food_kg,
        "recommended_per_person_kg": recommended_per_person_kg,
        "expected_waste_kg": expected_waste_kg,
        "expected_waste_pct": expected_waste_pct,
        "model_version": str(registry["model_version"]),
        "consumption_model_name": str(registry["consumption_model"]["best_name"]),
        "waste_model_name": str(registry["waste_model"]["best_name"]),
        "is_ood_attendance": is_ood,
        "ood_warning": ood_warning,
        "feedback_applied": feedback_cons_per_person_override is not None,
    }


def main() -> None:
    """CLI entry point: train Model A & Model B, evaluate, save artifacts, and demo inference."""
    out = train_and_save_all()
    reg = out["registry"]
    print("=== SIMULATED DATA (small-scale prototype evaluation) ===")
    print(f"Split counts: {reg['split_counts']}")
    print("\n--- Model A: Food Consumption Prediction (kg) ---")
    print(out["consumption_metrics"][["model", "val_mae_kg", "test_mae_kg", "test_rmse_kg", "test_r2"]].to_string(index=False))
    print(f"Selected Consumption Model: {reg['consumption_model']['best_name']}")

    print("\n--- Model B: Food Waste Prediction (kg, bounded <= 2.5 kg) ---")
    print(out["waste_metrics"][["model", "val_mae_kg", "test_mae_kg", "test_rmse_kg", "test_r2", "test_bound_violation_pct"]].to_string(index=False))
    print(f"Selected Waste Model: {reg['waste_model']['best_name']}")

    rec = recommend_preparation(
        selected_date="2026-11-01",
        meal_type="lunch",
        menu_type="Veg Biryani",
        number_of_people=10,
    )
    with open(config.NEXT_MEAL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print("\nSample Recommendation (2026-11-01 lunch, Veg Biryani, 10 people):")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
