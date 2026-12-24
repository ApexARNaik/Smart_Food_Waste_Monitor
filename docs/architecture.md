# Smart Food Waste Monitor — Closed-Loop Architecture

## 1. System Overview

The Smart Food Waste Monitor operates completely locally without Wi-Fi, MQTT, ThingSpeak, or cloud services:

1. **Hardware Layer (`firmware/`, `hardware/serial_reader.py`):**
   - NodeMCU ESP8266 reads a 10 kg bar-type load cell via HX711 (`D5` DOUT, `D6` SCK) and streams calibrated `Net Weight: X g` lines over USB Serial at `115200` baud.
   - `SerialMonitorManager` tracks connection state, separate valid-weight freshness (`5.0 s` stale timeout), measurement stability (`<= 15.0 g` spread across 3 consecutive readings), and preserves genuine hardware readings above `2.5 kg` (`outside_prediction_range = True`).

2. **Dual ML Pipelines (`ml/features.py`, `ml/train_predict.py`):**
   - **Model A (Consumption):** Predicts expected food consumption (`kg`) from date-derived features, meal type, menu, expected attendance, and strictly causal historical consumption/waste features.
   - **Model B (Waste):** Predicts expected waste (`kg`) from meal planning features, proposed preparation (`kg`), and causal historical waste features, bounded to `[0, min(2.5, proposed_prepared_kg)]`.
   - Six candidate estimators are evaluated on chronological `warmup (21) / train (165) / validation (42) / test (42)` splits; selection uses validation MAE and final reporting uses the untouched test set.
   - Serialized `.joblib` pipelines allow instant startup inference without retraining.

3. **Closed-Loop Session & Feedback Engine (`storage/database.py`, `ml/feedback.py`):**
   - **Meal Session Workflow:** Plan Meal -> Generate Recommendation (`predicted_consumption * 1.05`) -> Start Meal -> Measure Live Waste -> Validate & Finalize Once -> Compute `actual_consumption = actual_prepared - actual_waste` and `prediction_error`.
   - **Immediate Feedback (Mechanism A):** Smooths recent comparable real consumption-per-person observations (`alpha = 0.25`) into future recommendations without letting a single observation override the model.
   - **Periodic Retraining (Mechanism B):** Retrains candidate models on simulated bootstrap + finalized real records (weighted `3.0x`), promotes only when real sample count and validation criteria are satisfied, logs all runs in SQLite `model_history`, and supports version rollback.

4. **User Interfaces (`dashboard/app.py`, `dashboard/presentation.py`):**
   - `dashboard/app.py`: 4-section operational app (A. Meal Planner, B. Live Waste Monitor, C. Feedback & Learning, D. History & Analytics).
   - `dashboard/presentation.py`: Hardware-independent static demonstration view.
