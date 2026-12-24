# Smart Food Waste Monitor — Closed-Loop Verification Report

Date: 2026-12-24

## 1. Automated Verification Results (Observed)

### 1.1 Small-Scale Dataset (`ml/generate_dataset.py`)
- Rows: `270` (`2026-08-03` to `2026-10-31`, 90 days × 3 meals)
- Attendance: mean `8.5`, min `3`, max `16`
- Prepared: mean `3.677 kg`, min `1.072 kg`, max `7.709 kg`
- Consumed: mean `2.820 kg`, min `0.642 kg`, max `7.101 kg`
- Wasted: mean `0.857 kg`, min `0.030 kg`, max `2.500 kg` (all `<= 2.5 kg` and `prepared == consumed + wasted`)
- Original large-canteen dataset archived at `data/archive/food_waste_simulated_canteen_v1.csv`.

### 1.2 Dual ML Model Evaluation (`ml/train_predict.py`)
- Chronological split: `warmup=21`, `train=165`, `validation=42`, `test=42` (untouched test set)
- **Model A (Consumption):** Selected `Gradient Boosting Regressor` (`val_mae = 0.1779 kg`, `test_mae = 0.2252 kg`, `test_rmse = 0.2916 kg`, `test_r2 = 0.9635`).
- **Model B (Waste, bounded `<= 2.5 kg`):** Selected `Linear Regression` (`val_mae = 0.1672 kg`, `test_mae = 0.2008 kg`, `test_rmse = 0.2930 kg`, `test_r2 = 0.8447`, `16.67%` unconstrained bound violations caught).
- Serialized artifacts saved in `results/models/`: `consumption_pipeline.joblib`, `waste_pipeline.joblib`, `registry.json`.

### 1.3 Automated Test Suite (`pytest`)
- Command: `.\.venv\Scripts\python.exe -m pytest -v`
- Result: **22 passed in 14.53s**
  - `tests/test_closed_loop.py` (3 passed)
  - `tests/test_generate_dataset.py` (6 passed)
  - `tests/test_ml_pipeline.py` (5 passed)
  - `tests/test_serial_reader.py` (8 passed)

### 1.4 Dashboard Startup Checks
- `dashboard/app.py`: `GET /_stcore/health` returned **HTTP 200 (`ok`)**.
- `dashboard/presentation.py`: `GET /_stcore/health` returned **HTTP 200 (`ok`)**.

## 2. Pending Physical Hardware Verification (Manual)
- Live physical end-to-end meal session finalization with the ESP8266 + HX711 connected over USB Serial (`115200` baud) was not executed in this automated test environment and remains to be verified on the physical bin.
