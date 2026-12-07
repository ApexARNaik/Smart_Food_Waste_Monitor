"""Model training, evaluation, and next-meal preparation recommendation.

Implements Sections 8.4–8.6 of Smart_Food_Waste_Monitor_PRD.md.

Important assumptions & limitations:
    1. Simulated data only: All inputs and outputs are derived from the simulated
       dataset (``data_source = "simulated"``) and must not be presented as real
       canteen measurements.
    2. Expected-attendance proxy: ``students_served`` is used as a proxy for
       pre-meal ``students_expected`` on historical/test rows.
    3. Model-selection limitation: Following Section 8.4–8.5 of the PRD, the
       best model is selected directly on the 30-row test set (days 51–60) due
       to the small 129-row training set. In production with more data, a
       separate validation split or rolling time-series cross-validation should
       be used for model selection to avoid optimistic test-set selection bias.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

try:
    from ml import config
    from ml.features import (
        ALL_MODEL_FEATURES,
        TARGET_COLUMN,
        build_lag_features,
        build_next_meal_feature_row,
        create_preprocessor,
    )
    from ml.generate_dataset import validate_dataset
except ImportError:  # pragma: no cover - fallback when run directly
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml import config
    from ml.features import (
        ALL_MODEL_FEATURES,
        TARGET_COLUMN,
        build_lag_features,
        build_next_meal_feature_row,
        create_preprocessor,
    )
    from ml.generate_dataset import validate_dataset

# ============================================================================
# NEXT-MEAL INPUTS (PRD Section 8.5)
# Set any field to None to default to the same meal slot from last week.
# ============================================================================
NEXT_MEAL_CONFIG: dict[str, Any] = {
    "weekday": None,
    "meal": None,
    "menu": None,
    "students_expected": None,
    "planned_food_prepared_kg": None,
}
# ============================================================================


def load_dataset(csv_path: Path = config.SIMULATED_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the simulated canteen dataset."""
    df = pd.read_csv(csv_path)
    validate_dataset(df, expected_days=config.NUM_DAYS)
    return df


def split_dataset(
    featured_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform the chronological 21 / 129 / 30 split without shuffling."""
    expected_total = config.WARMUP_ROWS + config.TRAIN_ROWS + config.TEST_ROWS
    if len(featured_df) != expected_total:
        raise ValueError(
            f"Expected {expected_total} rows, got {len(featured_df)}."
        )

    warmup_end = config.WARMUP_ROWS
    train_end = warmup_end + config.TRAIN_ROWS

    warmup_df = featured_df.iloc[:warmup_end].copy()
    train_df = featured_df.iloc[warmup_end:train_end].copy()
    test_df = featured_df.iloc[train_end:].copy()

    if train_df[list(ALL_MODEL_FEATURES)].isna().any().any():
        raise ValueError("Training set contains unexpected NaN feature values.")
    if test_df[list(ALL_MODEL_FEATURES)].isna().any().any():
        raise ValueError("Test set contains unexpected NaN feature values.")

    return warmup_df, train_df, test_df


def bound_waste_prediction(
    predicted_waste: np.ndarray | float,
    prepared_kg: np.ndarray | float,
) -> np.ndarray | float:
    """Bound predicted waste to the physically valid range [0, prepared_kg]."""
    return np.clip(predicted_waste, 0.0, prepared_kg)


def calculate_recommendation(
    planned_prepared_kg: float,
    predicted_waste_kg: float,
    margin_factor: float = config.SAFETY_MARGIN_FACTOR,
) -> tuple[float, float, float]:
    """Compute bounded waste, estimated consumption, and recommended prep."""
    bounded_waste = float(bound_waste_prediction(predicted_waste_kg, planned_prepared_kg))
    estimated_consumption = max(0.0, float(planned_prepared_kg) - bounded_waste)
    recommended_prep = estimated_consumption * margin_factor
    return (
        round(bounded_waste, 2),
        round(estimated_consumption, 2),
        round(recommended_prep, 2),
    )


def _fit_models(
    train_df: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Fit all four PRD models strictly on the 129-row training set."""
    X_train = train_df[list(ALL_MODEL_FEATURES)]
    y_train = train_df[TARGET_COLUMN]

    # Baseline A: Historical average per meal type from training set only
    hist_means = train_df.groupby("meal")[TARGET_COLUMN].mean().to_dict()

    # Linear Regression pipeline
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("regressor", LinearRegression()),
        ]
    )
    lr_pipeline.fit(X_train, y_train)

    # Random Forest pipeline (fixed seed for reproducibility)
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=seed,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)

    return {
        "Historical average": hist_means,
        "Last-week average": "lag_same_meal_7d_mean_kg",
        "Linear Regression": lr_pipeline,
        "Random Forest": rf_pipeline,
    }


def _predict_with_model(
    model_name: str,
    model_obj: Any,
    feature_df: pd.DataFrame,
) -> np.ndarray:
    """Generate bounded waste predictions for a given model and feature frame."""
    if model_name == "Historical average":
        raw_preds = feature_df["meal"].map(model_obj).to_numpy(dtype=float)
    elif model_name == "Last-week average":
        raw_preds = feature_df[model_obj].to_numpy(dtype=float)
    else:
        raw_preds = model_obj.predict(feature_df[list(ALL_MODEL_FEATURES)])

    prepared = feature_df["food_prepared_kg"].to_numpy(dtype=float)
    return np.asarray(bound_waste_prediction(raw_preds, prepared), dtype=float)


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str]:
    """Train all four models, evaluate on test set, and select best model."""
    fitted_models = _fit_models(train_df, seed=seed)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    predictions_df = test_df[
        ["date", "weekday", "meal", "menu", "students_served", "food_prepared_kg", "food_wasted_kg", "data_source"]
    ].copy()

    raw_metrics: list[dict[str, Any]] = []
    for model_name, model_obj in fitted_models.items():
        y_pred = _predict_with_model(model_name, model_obj, test_df)
        col_slug = model_name.lower().replace(" ", "_").replace("-", "_")
        predictions_df[f"pred_{col_slug}_kg"] = np.round(y_pred, 2)

        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))
        raw_metrics.append(
            {
                "model": model_name,
                "mae_kg": mae,
                "rmse_kg": rmse,
            }
        )

    baseline_mae = next(
        m["mae_kg"] for m in raw_metrics if m["model"] == "Historical average"
    )
    for row in raw_metrics:
        if baseline_mae > 0:
            improvement = ((baseline_mae - row["mae_kg"]) / baseline_mae) * 100.0
        else:
            improvement = 0.0
        row["mae_improvement_vs_baseline_pct"] = round(improvement, 2)
        row["mae_kg"] = round(row["mae_kg"], 4)
        row["rmse_kg"] = round(row["rmse_kg"], 4)
        row["data_source"] = config.DATA_SOURCE_LABEL

    metrics_df = pd.DataFrame(raw_metrics)

    # Select best model by lowest MAE, with RMSE as tie-breaker
    best_row = metrics_df.sort_values(
        by=["mae_kg", "rmse_kg"], ascending=[True, True]
    ).iloc[0]
    best_model_name = str(best_row["model"])

    return metrics_df, predictions_df, fitted_models, best_model_name


def predict_next_meal(
    history_df: pd.DataFrame,
    fitted_models: dict[str, Any],
    best_model_name: str,
    weekday: str | None = None,
    meal: str | None = None,
    menu: str | None = None,
    students_expected: int | float | None = None,
    planned_food_prepared_kg: float | None = None,
) -> dict[str, Any]:
    """Predict next-meal waste and recommended preparation quantity."""
    next_feature_df, meta = build_next_meal_feature_row(
        history_df=history_df,
        weekday=weekday,
        meal=meal,
        menu=menu,
        students_expected=students_expected,
        planned_food_prepared_kg=planned_food_prepared_kg,
    )

    raw_pred = float(
        _predict_with_model(
            best_model_name, fitted_models[best_model_name], next_feature_df
        )[0]
    )
    planned_kg = float(meta["planned_food_prepared_kg"])
    pred_waste_kg, est_consumption_kg, rec_prep_kg = calculate_recommendation(
        planned_prepared_kg=planned_kg,
        predicted_waste_kg=raw_pred,
    )

    return {
        "data_source": config.DATA_SOURCE_LABEL,
        "banner": "SIMULATED DATA (not real canteen measurements)",
        "advisory_note": (
            "Advisory recommendation based on simulated data. Model selection "
            "uses test-set MAE/RMSE due to small training size (129 rows)."
        ),
        "best_model": best_model_name,
        "next_meal": meta,
        "predicted_waste_kg": pred_waste_kg,
        "estimated_consumption_kg": est_consumption_kg,
        "recommended_preparation_kg": rec_prep_kg,
        "safety_margin_pct": round((config.SAFETY_MARGIN_FACTOR - 1.0) * 100.0, 1),
    }


def save_outputs(
    metrics_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    next_meal_result: dict[str, Any],
    results_dir: Path = config.RESULTS_DIR,
) -> dict[str, Path]:
    """Save metrics CSV, test predictions CSV, MAE bar chart, and next-meal JSON."""
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / config.MODEL_METRICS_CSV_PATH.name
    preds_path = results_dir / config.TEST_PREDICTIONS_CSV_PATH.name
    chart_path = results_dir / config.MAE_CHART_PATH.name
    next_meal_path = results_dir / config.NEXT_MEAL_JSON_PATH.name

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(preds_path, index=False)

    with open(next_meal_path, "w", encoding="utf-8") as f:
        json.dump(next_meal_result, f, indent=2)

    # Bar chart of MAE per model (PRD Section 8.6 & 10 A6)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#7f8c8d", "#95a5a6", "#2980b9", "#27ae60"]
    bars = ax.bar(
        metrics_df["model"],
        metrics_df["mae_kg"],
        color=colors[: len(metrics_df)],
        edgecolor="#2c3e50",
    )
    ax.set_title("MAE by model (simulated data)")
    ax.set_ylabel("MAE (kg)")
    ax.set_ylim(0, max(metrics_df["mae_kg"]) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=15, ha="right")

    for bar, val in zip(bars, metrics_df["mae_kg"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(metrics_df["mae_kg"]) * 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    return {
        "metrics_csv": metrics_path,
        "predictions_csv": preds_path,
        "mae_chart": chart_path,
        "next_meal_json": next_meal_path,
    }


def print_console_report(
    metrics_df: pd.DataFrame,
    best_model_name: str,
    next_meal_result: dict[str, Any],
) -> None:
    """Print PRD-compliant console report with explicit simulated-data banner."""
    print("=== SIMULATED DATA (not real canteen measurements) ===")
    print(f"{'Model':<22} {'MAE (kg)':>10} {'RMSE (kg)':>11} {'vs Baseline':>13}")
    for _, row in metrics_df.iterrows():
        print(
            f"{row['model']:<22} "
            f"{row['mae_kg']:>10.2f} "
            f"{row['rmse_kg']:>11.2f} "
            f"{row['mae_improvement_vs_baseline_pct']:>12.2f}%"
        )

    nm = next_meal_result["next_meal"]
    print(f"\nBest model: {best_model_name}")
    print(
        f"Next meal: {nm['weekday']} {nm['meal']} ({nm['date']}), "
        f"{nm['menu']}, {nm['students_expected']} students, "
        f"{nm['planned_food_prepared_kg']:.1f} kg planned"
    )
    print(f"Predicted waste: {next_meal_result['predicted_waste_kg']:.1f} kg")
    print(
        f"Estimated consumption: {next_meal_result['estimated_consumption_kg']:.1f} kg"
    )
    print(
        f"Recommended preparation: {next_meal_result['recommended_preparation_kg']:.1f} kg "
        f"(consumption + {next_meal_result['safety_margin_pct']:.0f}% margin)"
    )


def run_pipeline(
    csv_path: Path = config.SIMULATED_DATASET_PATH,
    results_dir: Path = config.RESULTS_DIR,
    seed: int = config.RANDOM_SEED,
    next_meal_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full end-to-end ML pipeline and return structured results."""
    df = load_dataset(csv_path)
    featured_df = build_lag_features(df)
    warmup_df, train_df, test_df = split_dataset(featured_df)

    metrics_df, predictions_df, fitted_models, best_model_name = train_and_evaluate(
        train_df, test_df, seed=seed
    )

    overrides = next_meal_overrides if next_meal_overrides is not None else NEXT_MEAL_CONFIG
    next_meal_result = predict_next_meal(
        history_df=df,
        fitted_models=fitted_models,
        best_model_name=best_model_name,
        weekday=overrides.get("weekday"),
        meal=overrides.get("meal"),
        menu=overrides.get("menu"),
        students_expected=overrides.get("students_expected"),
        planned_food_prepared_kg=overrides.get("planned_food_prepared_kg"),
    )

    output_paths = save_outputs(
        metrics_df=metrics_df,
        predictions_df=predictions_df,
        next_meal_result=next_meal_result,
        results_dir=results_dir,
    )

    return {
        "warmup_rows": len(warmup_df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "metrics": metrics_df,
        "test_predictions": predictions_df,
        "best_model": best_model_name,
        "next_meal_prediction": next_meal_result,
        "output_paths": output_paths,
    }


def main() -> None:
    """CLI entry point for the ML training and prediction pipeline."""
    result = run_pipeline()
    print_console_report(
        metrics_df=result["metrics"],
        best_model_name=result["best_model"],
        next_meal_result=result["next_meal_prediction"],
    )
    print("\nSaved artifacts:")
    for key, path in result["output_paths"].items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
