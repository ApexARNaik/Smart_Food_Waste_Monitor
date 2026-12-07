# Smart Food Waste Monitor — Setup & Firmware Guide

Reference: [Smart_Food_Waste_Monitor_PRD.md](../Smart_Food_Waste_Monitor_PRD.md) (Sections 6, 7, 9, and 12).

## 1. Hardware Wiring (Verified)

- **Board:** NodeMCU ESP8266 1.0 (ESP-12E Module)
- **HX711 VCC / GND:** ESP8266 `3V3` / `GND`
- **HX711 DOUT (DT):** ESP8266 `D5` (`GPIO14`)
- **HX711 SCK:** ESP8266 `D6` (`GPIO12`)
- **Load cell:** 10 kg bar-type load cell (mounted with spacers, arrow pointing down)
- **Communication:** USB Serial only (`115200` baud). No Wi-Fi, ThingSpeak, or cloud credentials are needed.

> **Important (PRD Section 7.2):** Power on / connect the NodeMCU **only with the empty bin already in place** on the platform, because `waste_monitor.ino` tares automatically at startup.

## 2. Arduino IDE Setup

1. Install **ESP8266** board support in Arduino IDE (`Boards Manager` -> search `esp8266` by ESP8266 Community).
2. Select board: **Tools -> Board -> ESP8266 Boards -> NodeMCU 1.0 (ESP-12E Module)**.
3. Install the required library via **Sketch -> Include Library -> Manage Libraries...**:
   - **HX711 Arduino Library** by Bogdan Necula
4. Select the COM port under **Tools -> Port**.
5. If using Serial Monitor directly, set baud rate to **115200** (close Serial Monitor before connecting from the Streamlit dashboard, as only one application can hold the COM port at a time).

## 3. Optional Recalibration (`calibration.ino`)

The measured calibration factor `883.6947` counts/g is already configured at the top of `firmware/waste_monitor/waste_monitor.ino`. To recalibrate from scratch:

1. Open `firmware/calibration/calibration.ino` in Arduino IDE and click **Upload**.
2. Open Serial Monitor at **115200 baud** (or connect via the Streamlit dashboard).
3. Ensure the platform is completely empty and send `t` to tare.
4. Place a verified **1000 g** weight on the platform and send `c` to calibrate.
5. Update `float calibrationFactor = ...;` at the top of `firmware/waste_monitor/waste_monitor.ino` if the factor changed.

## 4. Upload & Run Main Sketch (`waste_monitor.ino`)

1. Place the **empty bin** on the platform.
2. Open `firmware/waste_monitor/waste_monitor.ino` in Arduino IDE and click **Upload**.
3. Close Arduino Serial Monitor, then launch the dashboard:
   ```powershell
   .\run.ps1
   ```
4. In the **LIVE FOOD WASTE MONITORING** tab, select the detected COM port and click **Connect**.

### Serial Monitor / Dashboard Commands (`waste_monitor.ino` & `calibration.ino`)
| Command | Action |
|---|---|
| `t` | Tare (zero) with the empty bin/platform in place |
| `c` | Calibrate using a known 1000 g weight placed on the platform |
| `h` | Print command help |
