"""Configuration constants for the Smart Food Waste Monitor ML pipeline.

All simulation parameters, file paths, and reproducibility settings are
centralized here in accordance with Section 8 of Smart_Food_Waste_Monitor_PRD.md.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SIMULATED_DATASET_PATH = DATA_DIR / "food_waste_simulated.csv"

# Reproducibility
RANDOM_SEED = 42

# Dataset dimensions (60 days x 3 meals = 180 rows)
NUM_DAYS = 60
START_DATE = "2026-09-07"  # Monday
MEALS = ("breakfast", "lunch", "dinner")
DATA_SOURCE_LABEL = "simulated"

REQUIRED_COLUMNS = (
    "date",
    "weekday",
    "meal",
    "menu",
    "students_served",
    "food_prepared_kg",
    "food_wasted_kg",
    "data_source",
)

# Attendance simulation rules (PRD Section 8.2)
BASE_ATTENDANCE = {
    "breakfast": 180,
    "lunch": 320,
    "dinner": 260,
}

WEEKDAY_ATTENDANCE_MULTIPLIER = {
    "Monday": 1.0,
    "Tuesday": 1.0,
    "Wednesday": 1.0,
    "Thursday": 1.0,
    "Friday": 1.0,
    "Saturday": 0.8,
    "Sunday": 0.6,
}

ATTENDANCE_NOISE_PCT = 0.08  # approximately +/- 8%

# Portion sizes in kg per student (PRD Section 8.2)
PORTION_SIZE_KG = {
    "breakfast": 0.25,
    "lunch": 0.45,
    "dinner": 0.40,
}

# Over-production habit and waste simulation parameters (PRD Section 8.2)
OVERPRODUCTION_FACTOR = 1.15
PREPARED_NOISE_STD = 0.03
PLATE_WASTE_MIN_PCT = 0.03
PLATE_WASTE_MAX_PCT = 0.08
WASTE_NOISE_STD_KG = 0.8
MIN_WASTE_KG = 0.30
WEEKLY_PERSISTENCE_WEIGHT = 0.35

# Rotating weekly menus per meal with popularity factors (~0.85 to 1.15)
MENUS_BY_MEAL = {
    "breakfast": (
        {"name": "Idli Sambar", "popularity": 1.12},
        {"name": "Poha", "popularity": 1.02},
        {"name": "Aloo Paratha", "popularity": 1.14},
        {"name": "Upma", "popularity": 0.88},
        {"name": "Masala Dosa", "popularity": 1.15},
        {"name": "Bread Omelette", "popularity": 0.96},
        {"name": "Puri Bhaji", "popularity": 1.05},
    ),
    "lunch": (
        {"name": "Rajma Chawal", "popularity": 1.12},
        {"name": "Dal Tadka & Roti", "popularity": 0.95},
        {"name": "Veg Biryani", "popularity": 1.14},
        {"name": "Kadi Pakora", "popularity": 0.86},
        {"name": "Chole Bhature", "popularity": 1.15},
        {"name": "Mixed Veg & Dal", "popularity": 0.90},
        {"name": "Paneer Pulao", "popularity": 1.06},
    ),
    "dinner": (
        {"name": "Paneer Butter Masala & Roti", "popularity": 1.14},
        {"name": "Dal Makhani & Rice", "popularity": 1.05},
        {"name": "Aloo Gobi & Roti", "popularity": 0.90},
        {"name": "Khichdi & Curd", "popularity": 0.87},
        {"name": "Egg Curry & Rice", "popularity": 1.02},
        {"name": "Chana Masala & Puri", "popularity": 1.08},
        {"name": "Veg Fried Rice & Manchurian", "popularity": 1.10},
    ),
}

# ML pipeline split and evaluation settings (PRD Sections 8.4–8.6)
MEALS_PER_DAY = len(MEALS)
WARMUP_DAYS = 7
TRAIN_DAYS = 43  # Days 8 to 50
TEST_DAYS = 10   # Days 51 to 60

WARMUP_ROWS = WARMUP_DAYS * MEALS_PER_DAY  # 21
TRAIN_ROWS = TRAIN_DAYS * MEALS_PER_DAY    # 129
TEST_ROWS = TEST_DAYS * MEALS_PER_DAY      # 30

SAFETY_MARGIN_FACTOR = 1.05  # +5% buffer on estimated consumption

# Output artifact paths
MODEL_METRICS_CSV_PATH = RESULTS_DIR / "model_metrics.csv"
TEST_PREDICTIONS_CSV_PATH = RESULTS_DIR / "test_predictions.csv"
MAE_CHART_PATH = RESULTS_DIR / "mae_comparison.png"
NEXT_MEAL_JSON_PATH = RESULTS_DIR / "next_meal_prediction.json"

