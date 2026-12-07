# Smart Food Waste Monitor — Verification Report

Date: 2026-12-07

## 1. Automated Software & Firmware Build Verification (Observed)

### 1.1 Automated Test Suite (`pytest`)
- Command: `.\.venv\Scripts\python.exe -m pytest -v`
- Result: **20 passed in 11.17s**
  - `tests/test_generate_dataset.py` (7 passed): schema, `data_source == "simulated"`, 180-row count, 60/60/60 meal distribution, chronological order & weekdays, physical constraints, reproducibility, save/reload validation, invalid-data rejection.
  - `tests/test_ml_pipeline.py` (6 passed): 7-day causal lag correctness, zero future data leakage, `21 / 129 / 30` chronological split, next-meal chronological metadata & lag consistency (rejecting mismatched weekday/meal overrides), prediction bounding & 5% margin calculation, reproducibility & `results/` artifacts.
  - `tests/test_serial_reader.py` (7 passed): protocol parsing for `waste_monitor.ino` (`Net Weight: X g`, including negative values) and `calibration.ino`, uncalibrated/not-tared/error/cal-factor parsing, mocked `SerialMonitorManager` lifecycle & CSV export, separate valid-weight freshness tracking (unrelated/malformed logs do not keep old weight live), weight invalidation on tare/error/calibration/reconnect, and port closure on connection failure.

### 1.2 ML Pipeline Execution (`ml/train_predict.py`)
- Command: `.\.venv\Scripts\python.exe ml/train_predict.py`
- Dataset: `data/food_waste_simulated.csv` (`180` rows, `data_source = simulated`)
- Observed Test-Set Metrics (Days 51–60, 30 rows):
  - `Historical average`: MAE `10.88 kg`, RMSE `14.85 kg` (`0.00%`)
  - `Last-week average`: MAE `11.36 kg`, RMSE `15.66 kg` (`-4.45%`)
  - `Linear Regression`: MAE `2.76 kg`, RMSE `3.55 kg` (`74.64%` MAE improvement)
  - `Random Forest`: MAE `5.70 kg`, RMSE `8.74 kg` (`47.59%` MAE improvement)
- Best Model: `Linear Regression`
- Next Chronological Meal (`2026-11-06`, Friday `breakfast`, `Masala Dosa`, `167` students, `55.2 kg` planned):
  - Predicted waste: `12.5 kg`
  - Estimated consumption: `42.7 kg`
  - Recommended preparation (`+5%` margin): `44.8 kg`

### 1.3 Firmware Compilation (`arduino-cli`)
- Board FQBN: `esp8266:esp8266:nodemcuv2` (`esp8266:esp8266` `3.1.2`, `HX711 Arduino Library` `0.7.5`)
- `firmware/calibration/calibration.ino`: **Compiled (exit code 0)** — `28,196` bytes RAM (`35%`), `241,164` bytes flash (`22%`).
- `firmware/waste_monitor/waste_monitor.ino` (USB-only, calibration factor `883.6947`): **Compiled (exit code 0)** — `28,200` bytes RAM (`35%`), `241,240` bytes flash (`23%`).

### 1.4 Dashboard & Launcher Verification
- `run.ps1`: PowerShell syntax verified (`run.ps1 syntax OK`).
- Streamlit headless startup (`dashboard/app.py` on port `8599`): `GET /_stcore/health` returned **HTTP 200 (`ok`)**.

---

## 2. Pending Physical Hardware Verification (Manual)

The following checks require the physical NodeMCU ESP8266 + HX711 + 10 kg load cell connected via USB and have **not** been executed in this automated environment:

1. **Upload & Startup Tare (A1):** Upload `firmware/waste_monitor/waste_monitor.ino` with the empty bin on the platform and verify `Net Weight: 0.0 g` (`±10 g`).
2. **1 kg Accuracy Check (A2):** Place a verified 1 kg weight on the platform and confirm `Net Weight` reads `1000 g ±20 g` with the configured `883.6947` counts/g factor.
3. **Live Dashboard Streaming (A3):** Launch `.\run.ps1`, select the COM port in **LIVE FOOD WASTE MONITORING**, click **Connect**, add food/weight to the bin, and verify the live graph updates within 1–2 seconds and exports cleanly to CSV.
4. **Serial Commands (A4):** Verify **Tare ('t')** and **Calibrate 1000 g ('c')** from the dashboard update the ESP8266 state over USB Serial without re-uploading.
