/*
 * Smart Food Waste Monitor — Main Weighing & ThingSpeak Upload Sketch
 * Hardware:
 *   - Board: NodeMCU ESP8266 1.0 (ESP-12E Module)
 *   - HX711 DOUT -> D5 (GPIO14)
 *   - HX711 SCK  -> D6 (GPIO12)
 *   - HX711 VCC  -> 3.3V, GND -> GND
 *
 * Libraries:
 *   - HX711 by Bogdan Necula
 *   - ThingSpeak by MathWorks
 *
 * Configuration:
 *   - Copy firmware/waste_monitor/secrets.example.h to firmware/waste_monitor/secrets.h
 *   - Set Wi-Fi credentials, ThingSpeak Channel ID, Write API Key, and calibration factor in secrets.h.
 *
 * Serial Monitor (115200 baud):
 *   - 't' : Retare (re-zero) the bin without restarting
 *   - 'h' : Print command help
 */

#include <Arduino.h>
#include <ESP8266WiFi.h>
#include <HX711.h>
#include <ThingSpeak.h>
#include <math.h>
#include <string.h>

#if __has_include("secrets.h")
  #include "secrets.h"
#else
  #include "secrets.example.h"
  #pragma message("Using secrets.example.h placeholders. Copy to secrets.h for real credentials and calibration.")
#endif

// ============================================================================
// CONFIGURATION (All credentials and calibration live in secrets.h)
// ============================================================================
const char* WIFI_SSID                = SECRET_WIFI_SSID;
const char* WIFI_PASSWORD            = SECRET_WIFI_PASS;
const unsigned long THINGSPEAK_CH_ID = SECRET_THINGSPEAK_CHANNEL_ID;
const char* THINGSPEAK_API_KEY       = SECRET_THINGSPEAK_WRITE_API_KEY;
const float CALIBRATION_FACTOR       = SECRET_CALIBRATION_FACTOR;  // ADC counts per gram
// ============================================================================

// Pin definitions (NodeMCU ESP8266)
constexpr uint8_t HX711_DOUT_PIN = D5;  // GPIO14
constexpr uint8_t HX711_SCK_PIN  = D6;  // GPIO12

// Timing & sampling constants
constexpr byte SAMPLE_COUNT                      = 10;
constexpr unsigned long SAMPLE_TIMEOUT_MS        = 500;
constexpr unsigned long SAMPLE_INTERVAL_MS       = 1000;   // Print net weight ~every 1 s
constexpr unsigned long UPLOAD_INTERVAL_MS       = 20000;  // ThingSpeak free tier: >= 15 s
constexpr unsigned long WIFI_RECONNECT_MS        = 10000;  // Non-blocking reconnect attempt interval
constexpr unsigned long WIFI_CLIENT_TIMEOUT_MS   = 5000;   // Network socket timeout
constexpr uint8_t THINGSPEAK_FIELD_WEIGHT_G      = 1;

HX711 scale;
WiFiClient wifiClient;

long tareOffset = 0;
bool isTared = false;
bool lastReadingValid = false;
float latestWeightGrams = 0.0f;

unsigned long lastSampleMs = 0;
unsigned long lastUploadMs = 0;
unsigned long lastWifiAttemptMs = 0;
bool wasWifiConnected = false;

bool isCalibrationConfigured() {
  return isfinite(CALIBRATION_FACTOR) && (fabsf(CALIBRATION_FACTOR) > 0.0001f);
}

bool areWifiCredentialsConfigured() {
  return (strlen(WIFI_SSID) > 0) && (strcmp(WIFI_SSID, "YOUR_WIFI_SSID") != 0);
}

bool areThingSpeakCredentialsConfigured() {
  return (THINGSPEAK_CH_ID > 0UL) &&
         (strlen(THINGSPEAK_API_KEY) > 0) &&
         (strcmp(THINGSPEAK_API_KEY, "YOUR_THINGSPEAK_WRITE_API_KEY") != 0);
}

bool readAverageRawWithTimeout(byte samples, double &outRawAvg) {
  double sum = 0.0;
  for (byte i = 0; i < samples; ++i) {
    if (!scale.wait_ready_timeout(SAMPLE_TIMEOUT_MS)) {
      return false;
    }
    sum += static_cast<double>(scale.read());
    yield();
  }
  outRawAvg = sum / static_cast<double>(samples);
  return true;
}

void performTare() {
  Serial.println(F("[TARE] Ensure the empty bin is in place on the platform. Taring..."));
  double rawAvg = 0.0;
  if (!readAverageRawWithTimeout(SAMPLE_COUNT, rawAvg)) {
    isTared = false;
    lastReadingValid = false;
    Serial.println(F("[ERROR] HX711 timeout during tare. Check 3.3V, GND, D5, D6 wiring."));
    return;
  }
  tareOffset = static_cast<long>(llround(rawAvg));
  scale.set_offset(tareOffset);
  if (isCalibrationConfigured()) {
    scale.set_scale(CALIBRATION_FACTOR);
  }
  isTared = true;
  Serial.print(F("[TARE] Complete. Offset = "));
  Serial.println(tareOffset);
}

void printHelp() {
  Serial.println(F("\n=== Smart Food Waste Monitor ==="));
  Serial.println(F("Serial commands (115200 baud):"));
  Serial.println(F("  t - Retare (zero) with current bin weight"));
  Serial.println(F("  h - Show this help\n"));
}

void handleSerialCommands() {
  while (Serial.available() > 0) {
    char cmd = static_cast<char>(Serial.read());
    if (cmd == '\r' || cmd == '\n' || cmd == ' ') {
      continue;
    }
    if (cmd == 't' || cmd == 'T') {
      performTare();
    } else if (cmd == 'h' || cmd == 'H') {
      printHelp();
    } else {
      Serial.print(F("[WARN] Unknown command: "));
      Serial.println(cmd);
    }
  }
}

void maintainWifiConnection(unsigned long now) {
  if (!areWifiCredentialsConfigured()) {
    return;
  }

  wl_status_t status = WiFi.status();
  if (status == WL_CONNECTED) {
    if (!wasWifiConnected) {
      wasWifiConnected = true;
      Serial.print(F("[WIFI] Connected. IP: "));
      Serial.println(WiFi.localIP());
    }
    return;
  }

  if (wasWifiConnected) {
    wasWifiConnected = false;
    Serial.println(F("[WIFI] Disconnected. Will attempt automatic reconnect..."));
  }

  if (now - lastWifiAttemptMs >= WIFI_RECONNECT_MS) {
    lastWifiAttemptMs = now;
    Serial.print(F("[WIFI] Connecting to "));
    Serial.println(WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}

void sampleAndPrint(unsigned long now) {
  if (now - lastSampleMs < SAMPLE_INTERVAL_MS) {
    return;
  }
  lastSampleMs = now;

  double rawAvg = 0.0;
  if (!readAverageRawWithTimeout(SAMPLE_COUNT, rawAvg)) {
    lastReadingValid = false;
    Serial.println(F("[ERROR] HX711 timeout while reading 10 samples. Skipping reading."));
    return;
  }

  double netCounts = isTared ? (rawAvg - static_cast<double>(tareOffset)) : rawAvg;

  if (!isCalibrationConfigured()) {
    lastReadingValid = false;
    Serial.print(F("[DIAGNOSTIC - UNCALIBRATED] Raw Avg: "));
    Serial.print(rawAvg, 1);
    Serial.print(F(" | Raw Net: "));
    Serial.print(netCounts, 1);
    Serial.println(F(" counts | ThingSpeak upload BLOCKED (set SECRET_CALIBRATION_FACTOR in secrets.h)"));
    return;
  }

  if (!isTared) {
    lastReadingValid = false;
    Serial.print(F("[NOT TARED] Raw Avg: "));
    Serial.print(rawAvg, 1);
    Serial.println(F(" counts | Send 't' with empty bin to tare."));
    return;
  }

  float weightGrams = static_cast<float>(netCounts / static_cast<double>(CALIBRATION_FACTOR));
  if (!isfinite(weightGrams)) {
    lastReadingValid = false;
    Serial.println(F("[ERROR] Computed non-finite weight reading."));
    return;
  }

  latestWeightGrams = weightGrams;
  lastReadingValid = true;

  Serial.print(F("Net Weight: "));
  Serial.print(latestWeightGrams, 1);
  Serial.println(F(" g"));
}

void uploadToThingSpeak(unsigned long now) {
  if (now - lastUploadMs < UPLOAD_INTERVAL_MS) {
    return;
  }
  lastUploadMs = now;

  if (!isCalibrationConfigured()) {
    Serial.println(F("[UPLOAD SKIPPED] Calibration not configured. Raw values will NOT be uploaded as grams."));
    return;
  }

  if (!isTared || !lastReadingValid || !isfinite(latestWeightGrams)) {
    Serial.println(F("[UPLOAD SKIPPED] No valid sensor reading available."));
    return;
  }

  if (!areWifiCredentialsConfigured() || !areThingSpeakCredentialsConfigured()) {
    Serial.println(F("[UPLOAD SKIPPED] Configure Wi-Fi and ThingSpeak credentials in secrets.h."));
    return;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println(F("[UPLOAD SKIPPED] Wi-Fi not connected."));
    return;
  }

  ThingSpeak.setField(THINGSPEAK_FIELD_WEIGHT_G, latestWeightGrams);
  int httpCode = ThingSpeak.writeFields(THINGSPEAK_CH_ID, THINGSPEAK_API_KEY);

  Serial.print(F("[THINGSPEAK] HTTP Response Code: "));
  Serial.print(httpCode);
  if (httpCode == 200) {
    Serial.println(F(" (OK)"));
  } else {
    Serial.println(F(" (Upload failed; will retry on next 20 s cycle)"));
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  printHelp();

  // Initialize HX711 and tare with the empty bin already in place (PRD FW-5)
  scale.begin(HX711_DOUT_PIN, HX711_SCK_PIN);
  if (!scale.wait_ready_timeout(2000)) {
    Serial.println(F("[ERROR] HX711 not detected at startup. Check 3.3V, GND, D5, D6."));
  } else {
    performTare();
  }

  if (!isCalibrationConfigured()) {
    Serial.println(F("[WARN] Calibration factor is 0/unconfigured. Running in raw diagnostic mode; uploads disabled."));
  }

  // Initialize Wi-Fi and ThingSpeak
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  wifiClient.setTimeout(WIFI_CLIENT_TIMEOUT_MS);
  ThingSpeak.begin(wifiClient);

  if (areWifiCredentialsConfigured()) {
    lastWifiAttemptMs = millis();
    Serial.print(F("[WIFI] Connecting to "));
    Serial.println(WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  } else {
    Serial.println(F("[WARN] Wi-Fi credentials are still placeholders in secrets.h."));
  }

  lastSampleMs = millis();
  lastUploadMs = millis();
}

void loop() {
  unsigned long now = millis();

  handleSerialCommands();
  maintainWifiConnection(now);
  sampleAndPrint(now);
  uploadToThingSpeak(now);
}
