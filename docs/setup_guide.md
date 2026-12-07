# Smart Food Waste Monitor — Setup & Firmware Guide

Reference: [Smart_Food_Waste_Monitor_PRD.md](../Smart_Food_Waste_Monitor_PRD.md) (Sections 6, 7, 9, and 12).

## 1. Hardware Wiring (Verified)

- **Board:** NodeMCU ESP8266 1.0 (ESP-12E Module)
- **HX711 VCC / GND:** ESP8266 `3V3` / `GND`
- **HX711 DOUT (DT):** ESP8266 `D5` (`GPIO14`)
- **HX711 SCK:** ESP8266 `D6` (`GPIO12`)
- **Load cell:** 10 kg bar-type load cell (mounted with spacers, arrow pointing down)

> **Important (PRD Section 7.2):** Power on the NodeMCU **only with the empty bin already in place** on the platform, because the main sketch tares automatically at startup.

## 2. Arduino IDE Setup

1. Install **ESP8266** board support in Arduino IDE (`Boards Manager` -> search `esp8266` by ESP8266 Community).
2. Select board: **Tools -> Board -> ESP8266 Boards -> NodeMCU 1.0 (ESP-12E Module)**.
3. Install required libraries via **Sketch -> Include Library -> Manage Libraries...**:
   - **HX711 Arduino Library** by Bogdan Necula
   - **ThingSpeak** by MathWorks
4. Select the COM port under **Tools -> Port**.
5. Open **Tools -> Serial Monitor** and set baud rate to **115200**.

## 3. Step 1 — Calibrate the Load Cell (`calibration.ino`)

1. Open `firmware/calibration/calibration.ino` in Arduino IDE and click **Upload**.
2. Open Serial Monitor at **115200 baud**.
3. Ensure the platform is completely empty and send `t` to tare.
4. Place a verified **1000 g** weight on the platform and send `c` to calibrate.
5. Note the printed `Calculated calibration factor (counts/g)` (supports negative values if load cell polarity is inverted).
   - You can send `t` or `c` again anytime to retare or recalibrate without re-uploading.

### Serial Monitor Commands (`calibration.ino`)
| Command | Action |
|---|---|
| `t` | Tare (zero) the empty platform |
| `c` | Calibrate using a known 1000 g weight |
| `h` | Print command help |

## 4. Step 2 — Configure & Upload Main Sketch (`waste_monitor.ino`)

1. Copy `firmware/waste_monitor/secrets.example.h` to `firmware/waste_monitor/secrets.h` (this file is excluded from Git via `.gitignore`).
2. Edit `firmware/waste_monitor/secrets.h` and fill in:
   - `SECRET_WIFI_SSID` and `SECRET_WIFI_PASS` (use a 2.4 GHz network or phone hotspot; ESP8266 cannot join captive portals or WPA2-Enterprise)
   - `SECRET_THINGSPEAK_CHANNEL_ID` and `SECRET_THINGSPEAK_WRITE_API_KEY` (Channel Field 1 named `Food waste (g)`)
   - `SECRET_CALIBRATION_FACTOR` (the value obtained from `calibration.ino`)
3. Place the **empty bin** on the platform.
4. Open `firmware/waste_monitor/waste_monitor.ino` in Arduino IDE and click **Upload**.
5. Open Serial Monitor at **115200 baud** to verify:
   - Startup tare completes
   - Net weight in grams prints every ~1 second (10-sample average)
   - ThingSpeak uploads every 20 seconds with `HTTP Response Code: 200`

### Serial Monitor Commands (`waste_monitor.ino`)
| Command | Action |
|---|---|
| `t` | Retare (re-zero) the bin without restarting |
| `h` | Print command help |

> **Diagnostic mode:** If `SECRET_CALIBRATION_FACTOR` is left at `0.0f`, the sketch prints raw HX711 readings for diagnostics and blocks ThingSpeak uploads so uncalibrated counts are never published as grams.
