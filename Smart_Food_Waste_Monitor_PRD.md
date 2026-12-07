# Product Requirements Document: Smart Food Waste Monitor

Prototype of an IoT weighing bin and ML waste predictor for college canteens · Version 1.0 · Dec 7, 2026

## 1. Overview

The Smart Food Waste Monitor is a working prototype with two parts that run side by side:

1. **Weighing bin (hardware + firmware).** A bin sits on a load-cell platform. An ESP8266 reads the weight through an HX711 amplifier and streams the net food weight over USB Serial (`115200` baud) to a local Streamlit dashboard, which shows a live graph and CSV export.
2. **Waste predictor (Python).** A program generates a simulated canteen dataset, then trains models that use the **previous week of meals and their measured waste** to predict the waste of the **next meal**. It reports MAE and RMSE for each model and recommends a preparation quantity.

The brief (Smart Food Waste Monitor: Build Brief) is the governing scope. The Phase-I presentation supplies background and the longer-term vision; anything in it that the brief does not ask for is listed under Future Scope (section 11).

**Important:** the ML part uses **simulated data only**. Every output that depends on it (CSV, console output, chart, report) must say so.

## 2. Problem and goals

**Problem.** Canteens decide how much to cook from experience and rough attendance, and rarely weigh discarded food. Without measured waste linked to meal, menu and attendance, staff cannot see which meals waste most or forecast how much to prepare.

**Goals**

- G1. Show that waste can be weighed live and cheaply (about ₹1,200 to 2,000).
- G2. Show weight readings accurate enough to trust (±20 g on 1 kg after calibration).
- G3. Show that a simple model, fed a week of history, predicts next-meal waste better than a plain historical average, and turns that into a preparation quantity.
- G4. Support SDG 12, Target 12.3 (halving food waste) with a reproducible, low-cost prototype.

**Non-goals:** real canteen data collection, a database, a meal-details web form, an OLED display, mobile apps, multi-bin support, and production-grade deployment (see section 11).

## 3. Users and demo audience

| Role | What they do | What they need |
|---|---|---|
| Canteen staff (target user) | Dispose of food into the bin, read the graph, review recommendations | Live reading, simple prep suggestion, advisory only |
| Builder / operator | Assemble, calibrate, power on, tare, run ML | One-page note, clear constants, repeatable steps |
| Evaluator / faculty | Watches the demo, reads the report | Three demo moments working, honest labelling of simulated data |

## 4. Demo success criteria

The finished demo must show all three:

1. **Live weighing.** Add food or rice to the bin and the live Streamlit weight graph updates within 1–2 seconds over USB Serial.
2. **Accurate readings.** A known 1 kg weight reads 1000 g ±20 g after calibration.
3. **Prediction.** The ML program prints the predicted waste for the next meal, the recommended preparation quantity, and MAE and RMSE for every model, trained on the simulated dataset.

## 5. System architecture

| Stage | Component | Output |
|---|---|---|
| Sense | Bar load cell (10 kg) under platform | Analog signal |
| Amplify | HX711 | 24-bit digital reading |
| Process | ESP8266 (NodeMCU) | Tare, 10-sample average, net weight in grams |
| Transmit | USB Serial (`115200` baud) | Net weight in grams (`Net Weight: X g`) every ~1 s |
| Display | Local Streamlit dashboard (`dashboard/app.py`) | Live line chart, tare/calibration controls, CSV export |
| Predict (separate) | Python script on a laptop | Simulated CSV, model metrics, next-meal prediction |

The hardware path and the ML path are **independent** in this build. The ML script reads only the simulated CSV. The CSV schema (section 8.2) is kept compatible with real readings so they can be swapped in later.

## 6. Hardware requirements

### 6.1 Bill of materials

| Item | Qty | Approx. cost (₹) | Notes |
|---|---|---|---|
| NodeMCU ESP8266 board | 1 | 300 to 500 | CP2102 version, micro USB |
| Load cell, 10 kg bar type | 1 | 100 to 250 | Often sold as a kit with the HX711 |
| HX711 amplifier module | 1 | 50 to 100 | Included in most load cell kits |
| Two boards, plywood or acrylic, about 25 × 25 cm | 2 | 200 to 500 | Top platform and base |
| Spacers and screws for the load cell | 1 set | 50 | M4 and M5 screws, two short spacers |
| Jumper wires and breadboard | 1 set | 200 | Female to female wires for the modules |
| Plastic bin or bucket, 5 to 10 litre | 1 | 200 to 400 | Must fit on the platform |
| Micro USB cable and 5 V adapter or power bank | 1 | Usually owned | Powers the ESP8266 |
| Known weight for calibration | 1 | Free | Sealed 1 kg packet of rice or sugar |

Total: about ₹1,200 to 2,000.

### 6.2 Mechanical build

- HW-1. One end of the bar load cell is screwed to the base board and the other end to the top board, with a spacer at each end so the bar can bend freely.
- HW-2. The arrow printed on the load cell points **down**.
- HW-3. The bin rests centred on the top board.
- HW-4. The ESP8266 and HX711 sit in a small box or are taped to the side of the base, **not under the bin**, away from spills.
- HW-5. The platform must not touch the base anywhere except through the load cell (otherwise readings drift or stick).

### 6.3 Wiring

| From | Wire or pin | To |
|---|---|---|
| Load cell | Red | HX711 E+ |
| Load cell | Black | HX711 E− |
| Load cell | White | HX711 A− |
| Load cell | Green | HX711 A+ |
| HX711 | VCC / GND | ESP8266 3V3 / GND |
| HX711 | DT | ESP8266 D5 (GPIO14) |
| HX711 | SCK | ESP8266 D6 (GPIO12) |

Wire colours vary by seller. If readings go **negative** when weight is added, swap the white and green wires.

## 7. Firmware requirements (Arduino IDE, C++)

**Setup:** install the ESP8266 board package and the library *HX711* (Bogdan Necula). No Wi-Fi or cloud libraries are required in the final USB-only build.

### 7.1 Calibration sketch

- FW-1. With the platform empty, tare.
- FW-2. Place the 1 kg packet and let the user adjust the calibration factor (serial input or keys) until the Serial Monitor reads 1000 g.
- FW-3. The final factor is written at the top of both sketches as a commented constant.

### 7.2 Main sketch

| ID | Requirement | Priority |
|---|---|---|
| FW-4 | Calibration factor configured in one clearly documented place at the top of `waste_monitor.ino` (`883.6947` counts/g). | Must |
| FW-5 | At start-up, tare with the **empty bin already on the platform**, so only food is counted (net weight = current weight − empty bin). | Must |
| FW-6 | Every 1 s, average 10 HX711 readings and print `Net Weight: X g` over USB Serial (`115200` baud), without silently clamping negative readings. | Must |
| FW-7 | Handle HX711 timeouts without indefinite blocking and avoid emitting invalid readings as valid weights. | Must |
| FW-8 | Support Serial command `'t'` to retare and `'c'` to recalibrate with a known 1000 g weight without restarting. | Must |

**Known limitation:** because tare happens at start-up, a power loss while food is in the bin causes that food to be zeroed on restart. The one-page note must say: *power on only with the empty bin in place*.

## 8. Machine learning requirements (Python)

Libraries: pandas, numpy, scikit-learn (xgboost optional). Delivered as a script or Jupyter notebook.

### 8.1 Core idea: learn from a week of history

The model does not guess from today's meal alone. For every meal it uses **the previous 7 days of meals and their measured waste** (lag features) to predict that meal's waste. The first 7 days of the dataset are the **initial history** (warm-up): they are used only to build lag features and are not predicted. Forecasts are **one step ahead**: the model always sees the real waste of the preceding week, then predicts the next meal.

### 8.2 Simulated dataset

60 days × 3 meals = **180 rows**, saved as `food_waste_simulated.csv`.

| Column | Type | Description |
|---|---|---|
| date | date | Day 1 to Day 60 (consecutive) |
| weekday | text | Monday to Sunday |
| meal | text | breakfast, lunch, dinner |
| menu | text | Menu item for that meal (small rotating list per meal) |
| students_served | int | Attendance for that meal |
| food_prepared_kg | float | Quantity cooked |
| food_wasted_kg | float | Waste weighed at the bin (target) |
| data_source | text | Always the value `simulated` |

**Simulation rules** (builder may tune constants; the aim is a realistic, learnable pattern):

- Attendance: base per meal (e.g. breakfast ≈ 180, lunch ≈ 320, dinner ≈ 260), scaled by weekday (weekdays 1.0, Saturday ≈ 0.8, Sunday ≈ 0.6), plus about ±8% random noise.
- Menu: each menu has a popularity factor (≈ 0.85 to 1.15) and a portion size in kg per student (breakfast ≈ 0.25, lunch ≈ 0.45, dinner ≈ 0.40). Menus rotate on a weekly cycle with some variation.
- Prepared: staff estimate from the same slot last week × portion × about 1.15, plus noise (this is the over-production habit).
- Wasted: `prepared − students × portion × popularity + plate waste (3% to 8% of consumed) + noise`, floored at about 0.3 kg. Unpopular menus and low-attendance days waste more. Waste should land at roughly 5% to 25% of food prepared.
- Waste must show weekly persistence, so that last week's waste is genuinely informative.
- **Labelling:** `data_source = simulated` on every row, and the script prints a banner "SIMULATED DATA" before results.

### 8.3 Features

| Group | Features |
|---|---|
| Current meal (known in advance) | weekday, meal, menu, students expected, food prepared (kg) |
| Weekly history (lags) | waste of the same meal on the same weekday last week; mean waste of the same meal type over the previous 7 days; mean waste across all meals in the previous 7 days; waste of the immediately preceding meal |

Categorical columns (weekday, meal, menu) are one-hot encoded. Lag features must be computed using **only past rows** (no leakage from the meal being predicted).

### 8.4 Train / test split and models

- Time-ordered split: **train on days 1 to 50, test on days 51 to 60** (30 test rows). Rows from days 1 to 7 serve as warm-up history, so about 129 rows are used for training. Never shuffle.
- Models compared:
  - **Baseline A: historical average**, the mean waste of the same meal type in the training data.
  - **Baseline B: last week's average**, the mean waste of the same meal type over the previous 7 days.
  - **Linear Regression**, using the features in 8.3.
  - **Random Forest**, using the features in 8.3 (fixed random seed).
  - **XGBoost** (optional), only if the library is installed.
- For each model print **MAE** and **RMSE** (kg) on the test set, plus the percentage improvement over Baseline A.

### 8.5 Next-meal prediction and preparation quantity

The script picks the best model by lowest test MAE (RMSE breaks ties), then predicts the meal that follows the last row of the dataset.

- Inputs for the next meal are set in a clearly marked block at the top of the script: weekday, meal, menu, students expected, planned food prepared (kg). Defaults: the same slot last week.
- The lag features come from the **most recent 7 days** in the dataset.
- Output:
  - Predicted waste Ŵ (kg).
  - Estimated consumption = planned prepared − Ŵ.
  - **Recommended preparation = estimated consumption × 1.05** (5% safety margin).
- Recommendations are **advisory**; staff review them before changing production.

Example console output:

```
=== SIMULATED DATA (not real canteen measurements) ===
Model                   MAE (kg)   RMSE (kg)
Historical average        x.xx       x.xx
Last-week average         x.xx       x.xx
Linear Regression         x.xx       x.xx
Random Forest             x.xx       x.xx
Best model: Random Forest
Next meal: Monday lunch, Menu X, 320 students, 150 kg planned
Predicted waste: xx.x kg
Recommended preparation: xxx.x kg (consumption + 5% margin)
```

### 8.6 Optional

Bar chart of MAE per model, saved as an image for the report, titled "MAE by model (simulated data)".

## 9. Dashboard (Local Streamlit)

- DB-1. A local Streamlit dashboard (`dashboard/app.py`) connects to the ESP8266 over USB Serial (`115200` baud) with automatic COM port detection.
- DB-2. Live hardware monitoring and simulated ML prediction are kept in completely separate, clearly labelled sections.
- DB-3. No Wi-Fi, ThingSpeak, or external cloud credentials are required.

## 10. Acceptance criteria

| # | Test | Pass condition |
|---|---|---|
| A1 | Empty bin after start-up | Reads 0 g ±10 g |
| A2 | 1 kg packet on platform | Reads 1000 g ±20 g |
| A3 | Add weight, watch live dashboard | USB Serial graph updates within ~1–2 s |
| A4 | Serial commands `'t'` / `'c'` | Tare and 1000 g calibration work over USB Serial without re-uploading |
| A5 | Run ML program end to end | Prints MAE, RMSE for every model, the best model, next-meal predicted waste and recommended preparation |
| A6 | Check simulated data labelling | `data_source = simulated` in the CSV, banner in the console, "simulated" in the chart title and the report |
| A7 | No data leakage | Lag features for each row use only earlier rows |
| A8 | Repeat the ML script | Same results (fixed random seed) |

**Calibration note:** a sealed 1 kg packet can itself be off by 10 to 15 g. Verify it on a kitchen scale first so it does not use up the ±20 g tolerance.

## 11. Out of scope and future scope

Not in this build (from the Phase-I presentation): cloud database, staff web form for meal details, OLED display at the bin, meal-wise trend dashboard with forecasts, real pilot data collection, LSTM or Prophet models, SMS feedback to students, second bin for edible vs inedible waste, camera-based waste classification, redirecting edible surplus to NGOs, and multiple weighing stations.

## 12. Deliverables

1. The assembled weighing bin with electronics, powered by USB.
2. Arduino sketches (calibration and main) with the calibration factor noted at the top.
3. ThingSpeak channel login, or channel shared with the team.
4. ML script or notebook, `food_waste_simulated.csv`, and the saved printed results (and optional MAE chart).
5. A one-page note covering: wiring photo, how to power on and tare (empty bin in place first), how to change WiFi settings, and how to run the ML program.

## 13. Build order

1. Buy parts, mount the load cell, wire everything.
2. Calibrate and get the ThingSpeak upload working.
3. Generate the simulated dataset and build the ML program.
4. Full test run against the acceptance table, fixes, hand over.

## 14. Risks and assumptions

| Risk or assumption | Mitigation |
|---|---|
| Campus WiFi may use a login page or WPA2-Enterprise, which the ESP8266 cannot join | Use a **phone hotspot** as the demo network; credentials live in one place |
| Load cell drift or a platform touching the base | Warm up for a few minutes; check clearance; re-tare empty |
| Wet or messy food on the platform | Electronics stay beside the bin; use a bin liner |
| Power loss with food in the bin zeroes that food on restart | Documented limitation; optional tare button (FW-10) |
| Only 129 training rows, so metrics are noisy | State this in the report; fixed seed; present results as a method demonstration |
| Simulated results look better than reality | Label as simulated everywhere; no claims about real canteens |
| Assumption: the "1 week of history" means the previous 7 days of all meals | Lag features in 8.3; the window length is one constant in the script |
| Assumption: prepared quantity is a known input for the next meal | Defaults to the same slot last week; editable in the script |
