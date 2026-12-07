# Smart Food Waste Monitor

Prototype of an IoT weighing bin (NodeMCU ESP8266 + HX711 + 10 kg bar-type load cell + ThingSpeak) and a Python ML waste predictor (trained on simulated canteen data) for college canteens.

See [Smart_Food_Waste_Monitor_PRD.md](Smart_Food_Waste_Monitor_PRD.md) for full requirements, acceptance criteria, and scope limitations.

## Project Structure

- `firmware/calibration/calibration.ino` — Load cell calibration sketch (stub)
- `firmware/waste_monitor/waste_monitor.ino` — Main weighing and ThingSpeak upload sketch (stub)
- `ml/config.py` — ML pipeline configuration (stub)
- `ml/generate_dataset.py` — Simulated dataset generator (stub)
- `ml/features.py` — Feature engineering module (stub)
- `ml/train_predict.py` — Training, evaluation, and next-meal prediction (stub)
- `data/` — Generated/simulated datasets
- `results/` — Model outputs and charts
- `tests/` — Unit tests
- `docs/setup_guide.md` — Setup and operation guide (stub)
- `requirements.txt` — Python dependencies

## Setup

Create and activate the virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
