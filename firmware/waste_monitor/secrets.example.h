#pragma once
/*
 * Example secrets header for Smart Food Waste Monitor.
 *
 * Instructions:
 *   1. Copy this file to "secrets.h" in the same directory (firmware/waste_monitor/secrets.h).
 *   2. Replace the placeholder values below with your real Wi-Fi, ThingSpeak, and calibration values.
 *   3. "secrets.h" is ignored by Git so credentials are never committed.
 */

#define SECRET_WIFI_SSID               "YOUR_WIFI_SSID"
#define SECRET_WIFI_PASS               "YOUR_WIFI_PASSWORD"

#define SECRET_THINGSPEAK_CHANNEL_ID   0UL
#define SECRET_THINGSPEAK_WRITE_API_KEY "YOUR_THINGSPEAK_WRITE_API_KEY"

// Calibration factor in ADC counts per gram from calibration.ino.
// Leave as 0.0f until calibrated; uncalibrated mode prints raw diagnostics and blocks uploads.
#define SECRET_CALIBRATION_FACTOR      0.0f
