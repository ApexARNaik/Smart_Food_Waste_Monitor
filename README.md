# Smart Food Waste Monitor

Adaptive, closed-loop food preparation recommendation and IoT waste monitoring prototype (NodeMCU ESP8266 + HX711 + 10 kg bar-type load cell over USB Serial `115200` baud), completely local with SQLite persistence and scikit-learn dual-model pipelines.

## Project Structure

- `firmware/calibration/calibration.ino` — Standalone load cell calibration sketch (untouched)
- `firmware/waste_monitor/waste_monitor.ino` — USB-only weighing sketch (`115200` baud, untouched)
- `hardware/serial_reader.py` — USB Serial protocol parser, stability indicator, and thread-safe monitor
- `storage/database.py` — Local SQLite persistence (`meal_sessions`, `model_history`) & CSV export
- `ml/config.py` — Small-scale prototype configuration (`MAX_PREDICTED_WASTE_KG = 2.5`)
- `ml/generate_dataset.py` — Small-scale simulated dataset generator (`270` rows, `<= 2.5 kg` waste)
- `ml/features.py` — Causal historical feature engineering (zero future/current-meal leakage)
- `ml/train_predict.py` — Dual-model training (Consumption + Waste), serialization, & recommendation engine
- `ml/feedback.py` — Session finalization validation, smoothed feedback, retraining, promotion, & rollback
- `dashboard/app.py` — 4-section closed-loop Streamlit dashboard (Planner, Live Monitor, Feedback, Analytics)
- `dashboard/presentation.py` — Standalone static closed-loop presentation dashboard
- `data/food_waste_simulated.csv` — Small-scale bootstrap dataset (`data_source = simulated`)
- `data/archive/food_waste_simulated_canteen_v1.csv` — Archived original large-canteen dataset
- `results/models/` — Serialized `consumption_pipeline.joblib`, `waste_pipeline.joblib`, and `registry.json`
- `docs/architecture.md` — System architecture and closed-loop data flow
- `docs/verification_report.md` — Automated verification results and pending manual hardware checks

## PowerShell Commands

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Regenerate the Small-Scale Simulated Dataset
```powershell
.\.venv\Scripts\python.exe ml/generate_dataset.py
```

### 3. Train and Serialize Dual ML Models
```powershell
.\.venv\Scripts\python.exe ml/train_predict.py
```

### 4. Run the Dashboards
**Main Closed-Loop Dashboard:**
```powershell
.\run.ps1
```
*(or `.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py`)*

**Standalone Presentation Dashboard:**
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/presentation.py
```

### 5. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
