/*
 * Smart Food Waste Monitor — Load Cell Calibration Sketch
 * Hardware:
 *   - Board: NodeMCU ESP8266 1.0 (ESP-12E Module)
 *   - HX711 DOUT -> D5 (GPIO14)
 *   - HX711 SCK  -> D6 (GPIO12)
 *   - HX711 VCC  -> 3.3V, GND -> GND
 *
 * Libraries:
 *   - HX711 by Bogdan Necula
 *
 * Serial Monitor (115200 baud, No line ending or Newline):
 *   - 't' : Tare (zero) the empty platform
 *   - 'c' : Calibrate using a known 1000 g weight placed on the platform
 *   - 'h' : Print command help
 */

#include <Arduino.h>
#include <HX711.h>
#include <math.h>

// Pin definitions (NodeMCU ESP8266)
constexpr uint8_t HX711_DOUT_PIN = D5;  // GPIO14
constexpr uint8_t HX711_SCK_PIN  = D6;  // GPIO12

// Calibration parameters
constexpr float KNOWN_WEIGHT_G          = 1000.0f;
constexpr byte  SAMPLE_COUNT            = 10;
constexpr unsigned long SAMPLE_TIMEOUT_MS = 500;
constexpr unsigned long PRINT_INTERVAL_MS = 1000;
// Minimum net ADC counts required for a 1000 g weight to reject empty/faulty calibrations
constexpr double MIN_CAL_SIGNAL_COUNTS  = 1000.0;

HX711 scale;

long tareOffset = 0;
bool isTared = false;
bool isCalibrated = false;
float calibrationFactor = 0.0f;  // ADC counts per gram (supports negative values)
unsigned long lastPrintMs = 0;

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

void printHelp() {
  Serial.println(F("\n=== Smart Food Waste Monitor: Calibration ==="));
  Serial.println(F("Commands (115200 baud):"));
  Serial.println(F("  t - Tare empty platform (do this first, and anytime to re-zero)"));
  Serial.println(F("  c - Calibrate with a known 1000 g weight on the platform"));
  Serial.println(F("  h - Show this help\n"));
}

void performTare() {
  Serial.println(F("[TARE] Ensure the platform is completely empty. Measuring..."));
  double rawAvg = 0.0;
  if (!readAverageRawWithTimeout(SAMPLE_COUNT, rawAvg)) {
    Serial.println(F("[ERROR] HX711 timeout during tare. Check 3.3V, GND, D5 (DOUT), D6 (SCK) wiring."));
    return;
  }
  tareOffset = static_cast<long>(llround(rawAvg));
  scale.set_offset(tareOffset);
  isTared = true;
  Serial.print(F("[TARE] Done. Offset = "));
  Serial.println(tareOffset);
}

void performCalibration() {
  if (!isTared) {
    Serial.println(F("[CAL] Please tare the empty platform first using command 't'."));
    return;
  }

  Serial.println(F("[CAL] Measuring 1000 g known weight..."));
  double rawAvg = 0.0;
  if (!readAverageRawWithTimeout(SAMPLE_COUNT, rawAvg)) {
    Serial.println(F("[ERROR] HX711 timeout during calibration. Check wiring."));
    return;
  }

  double netCounts = rawAvg - static_cast<double>(tareOffset);
  if (fabs(netCounts) < MIN_CAL_SIGNAL_COUNTS) {
    Serial.print(F("[CAL REJECTED] Measured signal too small (net counts = "));
    Serial.print(netCounts, 1);
    Serial.println(F("). Place the 1000 g weight on the platform and verify load cell wiring."));
    return;
  }

  calibrationFactor = static_cast<float>(netCounts / static_cast<double>(KNOWN_WEIGHT_G));
  scale.set_scale(calibrationFactor);
  isCalibrated = true;

  Serial.println(F("[CAL] Calibration successful!"));
  Serial.print(F("[CAL] Net ADC counts for 1000 g: "));
  Serial.println(netCounts, 1);
  Serial.print(F("[CAL] Calculated calibration factor (counts/g): "));
  Serial.println(calibrationFactor, 4);
  Serial.println(F("[CAL] Copy this value into firmware/waste_monitor/secrets.h as SECRET_CALIBRATION_FACTOR."));
}

void handleSerialCommands() {
  while (Serial.available() > 0) {
    char cmd = static_cast<char>(Serial.read());
    if (cmd == '\r' || cmd == '\n' || cmd == ' ') {
      continue;
    }
    if (cmd == 't' || cmd == 'T') {
      performTare();
    } else if (cmd == 'c' || cmd == 'C') {
      performCalibration();
    } else if (cmd == 'h' || cmd == 'H') {
      printHelp();
    } else {
      Serial.print(F("[WARN] Unknown command: "));
      Serial.println(cmd);
      printHelp();
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  printHelp();

  scale.begin(HX711_DOUT_PIN, HX711_SCK_PIN);

  if (!scale.wait_ready_timeout(2000)) {
    Serial.println(F("[ERROR] HX711 not detected at startup! Check 3.3V power and D5/D6 connections."));
  } else {
    Serial.println(F("[OK] HX711 detected. Send 't' with an empty platform to tare."));
  }
}

void loop() {
  handleSerialCommands();

  unsigned long now = millis();
  if (now - lastPrintMs < PRINT_INTERVAL_MS) {
    return;
  }
  lastPrintMs = now;

  double rawAvg = 0.0;
  if (!readAverageRawWithTimeout(SAMPLE_COUNT, rawAvg)) {
    Serial.println(F("[ERROR] HX711 not ready (timeout). Check connections."));
    return;
  }

  double netCounts = isTared ? (rawAvg - static_cast<double>(tareOffset)) : rawAvg;

  if (isCalibrated) {
    float weightGrams = static_cast<float>(netCounts / static_cast<double>(calibrationFactor));
    Serial.print(F("Weight: "));
    Serial.print(weightGrams, 1);
    Serial.print(F(" g | Calibration Factor: "));
    Serial.print(calibrationFactor, 4);
    Serial.print(F(" counts/g | Raw Net: "));
    Serial.println(netCounts, 1);
  } else if (isTared) {
    Serial.print(F("[UNCALIBRATED] Raw Net: "));
    Serial.print(netCounts, 1);
    Serial.println(F(" counts (place 1000 g and send 'c' to calibrate)"));
  } else {
    Serial.print(F("[NOT TARED] Raw Avg: "));
    Serial.print(rawAvg, 1);
    Serial.println(F(" counts (empty platform and send 't' to tare)"));
  }
}
