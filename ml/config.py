"""Configuration constants for the Smart Food Waste Monitor closed-loop ML system.

Supports small-scale prototype dataset generation, dual-model training
(consumption + waste), bounded waste predictions (MAX_PREDICTED_WASTE_KG = 2.5),
SQLite persistence, and closed-loop feedback retraining.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARCHIVE_DIR = DATA_DIR / "archive"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

SIMULATED_DATASET_PATH = DATA_DIR / "food_waste_simulated.csv"
ARCHIVE_DATASET_PATH = ARCHIVE_DIR / "food_waste_simulated_canteen_v1.csv"
DB_PATH = DATA_DIR / "food_waste_monitor.db"

CONSUMPTION_MODEL_PATH = MODELS_DIR / "consumption_pipeline.joblib"
WASTE_MODEL_PATH = MODELS_DIR / "waste_pipeline.joblib"
MODEL_REGISTRY_PATH = MODELS_DIR / "registry.json"

# Reproducibility
RANDOM_SEED = 42

# Small-scale prototype dataset dimensions (90 days x 3 meals = 270 rows)
NUM_DAYS = 90
START_DATE = "2026-08-03"  # Monday
MEALS = ("breakfast", "lunch", "dinner")
MEALS_PER_DAY = len(MEALS)
DATA_SOURCE_SIMULATED = "simulated"
DATA_SOURCE_REAL = "real_hardware"

DATASET_COLUMNS = (
    "session_id",
    "date",
    "day_of_week",
    "meal_type",
    "menu_type",
    "number_of_people",
    "food_prepared_kg",
    "food_consumed_kg",
    "food_wasted_kg",
    "waste_percentage",
    "data_source",
)

# Small-scale attendance ranges per meal (prototype scale)
ATTENDANCE_RANGE = {
    "breakfast": (4, 12),
    "lunch": (6, 16),
    "dinner": (5, 14),
}

WEEKDAY_ATTENDANCE_MULTIPLIER = {
    "Monday": 1.0,
    "Tuesday": 1.0,
    "Wednesday": 1.0,
    "Thursday": 1.0,
    "Friday": 1.0,
    "Saturday": 0.85,
    "Sunday": 0.70,
}

# Portion sizes in kg per person
PORTION_SIZE_KG = {
    "breakfast": 0.22,
    "lunch": 0.38,
    "dinner": 0.34,
}

# Physical & prediction constraints
MAX_PREDICTED_WASTE_KG = 2.5
DEFAULT_SAFETY_BUFFER_PCT = 0.05  # 5% safety buffer
NEGATIVE_TOLERANCE_G = -10.0      # Measurements below -10 g are invalid
STABILITY_WINDOW_SAMPLES = 3
STABILITY_TOLERANCE_G = 15.0      # Max-min spread <= 15 g for stable reading

# Out-of-distribution attendance guardrails
OOD_MIN_ATTENDANCE = 1
OOD_MAX_ATTENDANCE = 25

# Closed-loop feedback & retraining settings
FEEDBACK_SMOOTHING_ALPHA = 0.25
AUTO_RETRAIN_INTERVAL_SESSIONS = 10
REAL_SAMPLE_BASE_WEIGHT = 3.0
MIN_REAL_VALIDATION_SAMPLES = 5

# Rotating menus per meal with popularity factors (~0.85 to 1.15)
MENUS_BY_MEAL = {
    "breakfast": (
        {"name": "Idli Sambar", "popularity": 1.10},
        {"name": "Poha", "popularity": 1.00},
        {"name": "Aloo Paratha", "popularity": 1.12},
        {"name": "Upma", "popularity": 0.88},
        {"name": "Masala Dosa", "popularity": 1.14},
        {"name": "Bread Omelette", "popularity": 0.96},
        {"name": "Puri Bhaji", "popularity": 1.04},
    ),
    "lunch": (
        {"name": "Rajma Chawal", "popularity": 1.10},
        {"name": "Dal Tadka & Roti", "popularity": 0.95},
        {"name": "Veg Biryani", "popularity": 1.14},
        {"name": "Kadi Pakora", "popularity": 0.86},
        {"name": "Chole Bhature", "popularity": 1.15},
        {"name": "Mixed Veg & Dal", "popularity": 0.90},
        {"name": "Paneer Pulao", "popularity": 1.06},
    ),
    "dinner": (
        {"name": "Paneer Butter Masala & Roti", "popularity": 1.12},
        {"name": "Dal Makhani & Rice", "popularity": 1.04},
        {"name": "Aloo Gobi & Roti", "popularity": 0.90},
        {"name": "Khichdi & Curd", "popularity": 0.87},
        {"name": "Egg Curry & Rice", "popularity": 1.02},
        {"name": "Chana Masala & Puri", "popularity": 1.08},
        {"name": "Veg Fried Rice & Manchurian", "popularity": 1.10},
    ),
}

# Chronological split sizes (total 270 rows = 21 warmup + 165 train + 42 val + 42 test)
WARMUP_DAYS = 7
WARMUP_ROWS = WARMUP_DAYS * MEALS_PER_DAY  # 21
TRAIN_DAYS = 55
TRAIN_ROWS = TRAIN_DAYS * MEALS_PER_DAY    # 165
VAL_DAYS = 14
VAL_ROWS = VAL_DAYS * MEALS_PER_DAY        # 42
TEST_DAYS = 14
TEST_ROWS = TEST_DAYS * MEALS_PER_DAY      # 42

# Output artifact paths
CONSUMPTION_METRICS_CSV = RESULTS_DIR / "consumption_model_metrics.csv"
WASTE_METRICS_CSV = RESULTS_DIR / "waste_model_metrics.csv"
TEST_PREDICTIONS_CSV = RESULTS_DIR / "test_predictions.csv"
MAE_CHART_PATH = RESULTS_DIR / "mae_comparison.png"
NEXT_MEAL_JSON_PATH = RESULTS_DIR / "next_meal_prediction.json"
