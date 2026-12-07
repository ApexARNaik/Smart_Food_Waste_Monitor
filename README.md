# Smart Food Waste Monitor

Prototype of an IoT weighing bin (NodeMCU ESP8266 + HX711 + 10 kg bar-type load cell over USB Serial) and a Python ML waste predictor (trained on simulated canteen data) with a local Streamlit demonstration dashboard.

See [Smart_Food_Waste_Monitor_PRD.md](Smart_Food_Waste_Monitor_PRD.md) for requirements, acceptance criteria, and scope limitations, and [docs/setup_guide.md](docs/setup_guide.md) for Arduino IDE wiring, calibration, and upload instructions.

## Project Structure

- `firmware/calibration/calibration.ino` — Standalone load cell calibration sketch (`115200` baud: `'t'`, `'c'`, `'h'`)
- `firmware/waste_monitor/waste_monitor.ino` — USB-only main weighing sketch (`115200` baud, calibration factor `883.6947` counts/g, commands `'t'`, `'c'`, `'h'`)
- `hardware/serial_reader.py` — USB Serial protocol parser and thread-safe monitor manager
- `dashboard/app.py` — Functional Streamlit dashboard (Live Hardware Monitoring + Simulated ML Prediction)
- `dashboard/presentation.py` — Standalone static presentation dashboard (for PPT, poster, and report screenshots)
- `ml/config.py` — Simulation, split, and path configuration
- `ml/generate_dataset.py` — Simulated 60-day / 180-row canteen dataset generator
- `ml/features.py` — Current-meal and strictly causal 7-day lag feature engineering
- `ml/train_predict.py` — Model comparison, evaluation, chart export, and next-meal recommendation
- `data/food_waste_simulated.csv` — Generated simulated dataset (`data_source = simulated`)
- `results/` — Saved model metrics, test predictions, MAE chart, and next-meal JSON
- `tests/` — Automated unit tests for dataset generation, ML pipeline, and serial communication
- `docs/verification_report.md` — Automated test results and pending physical hardware checks
- `run.ps1` — PowerShell launcher for the Streamlit dashboard

## Setup & Execution Commands

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Simulated Dataset
```powershell
.\.venv\Scripts\python.exe ml/generate_dataset.py
```

### 3. Run ML Training, Evaluation & Next-Meal Prediction
```powershell
.\.venv\Scripts\python.exe ml/train_predict.py
```

### 4. Launch Dashboards

**Functional Dashboard (Live Hardware + ML Prediction):**
```powershell
.\run.ps1
```
Or directly:
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

**Standalone Presentation Dashboard (Static Demo for Screenshots):**
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/presentation.py
```

### 5. Run All Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
