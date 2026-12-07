/*
 * Smart Food Waste Monitor — USB-Only Weighing & Diagnostics Sketch
 * Hardware:
 *   - Board: NodeMCU ESP8266 1.0 (ESP-12E Module)
 *   - HX711 DOUT -> D5 (GPIO14)
 *   - HX711 SCK  -> D6 (GPIO12)
 *   - HX711 VCC  -> 3.3V, GND -> GND
 *
 * Libraries:
 *   - HX711 by Bogdan Necula
 *
 * Serial Protocol (115200 baud, USB-only):
 *   - 't' : Tare (zero) with the empty bin on the platform
 *   - 'c' : Calibrate using a known 1000 g weight placed on the platform
 *   - 'h' : Print command help
 *
 * Output format:
 *   - Calibrated:   "Net Weight: <grams> g" (negative values are NOT clamped)
 *   - Uncalibrated: "[DIAGNOSTIC - UNCALIBRATED] Raw Avg: <raw> | Raw Net: <net> counts"
 *   - Not tared:    "[NOT TARED] Raw Avg: <raw> counts | Send 't' with empty bin to tare."
 *   - Timeout:      "[ERROR] HX711 timeout while reading 10 samples. Skipping reading."
 */

#include <Arduino.h>
#include <HX711.h>
#include <math.h>

// ============================================================================
// CALIBRATION CONFIGURATION
// Measured calibration factor in ADC counts per gram (from calibration.ino).
// ============================================================================
float calibrationFactor = 883.6947f;
// ============================================================================

// Pin definitions (NodeMCU ESP8266)
constexpr uint8_t HX711_DOUT_PIN = D5;  // GPIO14
constexpr uint8_t HX711_SCK_PIN  = D6;  // GPIO12

// Sampling & calibration constants
constexpr float KNOWN_WEIGHT_G            = 1000.0f;
constexpr byte  SAMPLE_COUNT              = 10;
constexpr unsigned long SAMPLE_TIMEOUT_MS = 500;
constexpr unsigned long SAMPLE_INTERVAL_MS = 1000;  // 10-sample average every ~1 s
constexpr double MIN_CAL_SIGNAL_COUNTS    = 1000.0;

HX711 scale;

long tareOffset = 0;
bool isTared = false;
unsigned long lastSampleMs = 0;

bool isCalibrationConfigured() {
  return isfinite(calibrationFactor) && (fabsf(calibrationFactor) > 0.0001f);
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

void printHelp() {
  Serial.println(F("\n=== Smart Food Waste Monitor (USB Serial) ==="));
  Serial.println(F("Serial commands (115200 baud):"));
  Serial.println(F("  t - Tare (zero) with the empty bin on the platform"));
  Serial.println(F("  c - Calibrate with a known 1000 g weight on the platform"));
  Serial.println(F("  h - Show this help\n"));
}

void performTare() {
  Serial.println(F("[TARE] Ensure the empty bin is in place on the platform. Taring..."));
  double rawAvg = 0.0;
  if (!readAverageRawWithTimeout(SAMPLE_COUNT, rawAvg)) {
    isTared = false;
    Serial.println(F("[ERROR] HX711 timeout during tare. Check 3.3V, GND, D5, D6 wiring."));
    return;
  }
  tareOffset = static_cast<long>(llround(rawAvg));
  scale.set_offset(tareOffset);
  if (isCalibrationConfigured()) {
    scale.set_scale(calibrationFactor);
  }
  isTared = true;
  Serial.print(F("[TARE] Complete. Offset = "));
  Serial.println(tareOffset);
}

void performCalibration() {
  if (!isTared) {
    Serial.println(F("[CAL] Please tare the empty bin/platform first using command 't'."));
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
    Serial.println(F("). Place a 1000 g weight on the platform and retry."));
    return;
  }

  calibrationFactor = static_cast<float>(netCounts / static_cast<double>(KNOWN_WEIGHT_G));
  scale.set_scale(calibrationFactor);

  Serial.println(F("[CAL] Calibration successful!"));
  Serial.print(F("[CAL] Calculated calibration factor (counts/g): "));
  Serial.println(calibrationFactor, 4);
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
    }
  }
}

void sampleAndPrint(unsigned long now) {
  if (now - lastSampleMs < SAMPLE_INTERVAL_MS) {
    return;
  }
  lastSampleMs = now;

  double rawAvg = 0.0;
  if (!readAverageRawWithTimeout(SAMPLE_COUNT, rawAvg)) {
    Serial.println(F("[ERROR] HX711 timeout while reading 10 samples. Skipping reading."));
    return;
  }

  double netCounts = isTared ? (rawAvg - static_cast<double>(tareOffset)) : rawAvg;

  if (!isCalibrationConfigured()) {
    Serial.print(F("[DIAGNOSTIC - UNCALIBRATED] Raw Avg: "));
    Serial.print(rawAvg, 1);
    Serial.print(F(" | Raw Net: "));
    Serial.print(netCounts, 1);
    Serial.println(F(" counts"));
    return;
  }

  if (!isTared) {
    Serial.print(F("[NOT TARED] Raw Avg: "));
    Serial.print(rawAvg, 1);
    Serial.println(F(" counts | Send 't' with empty bin to tare."));
    return;
  }

  float weightGrams = static_cast<float>(netCounts / static_cast<double>(calibrationFactor));
  if (!isfinite(weightGrams)) {
    Serial.println(F("[ERROR] Computed non-finite weight reading."));
    return;
  }

  // Negative readings are preserved (not silently clamped to zero)
  Serial.print(F("Net Weight: "));
  Serial.print(weightGrams, 1);
  Serial.println(F(" g"));
}

void setup() {
  Serial.begin(115200);
  delay(200);
  printHelp();

  // Initialize HX711 and tare with the empty bin already in place
  scale.begin(HX711_DOUT_PIN, HX711_SCK_PIN);
  if (!scale.wait_ready_timeout(2000)) {
    Serial.println(F("[ERROR] HX711 not detected at startup. Check 3.3V, GND, D5, D6."));
  } else {
    performTare();
  }

  if (!isCalibrationConfigured()) {
    Serial.println(F("[WARN] Calibration factor is 0/unconfigured. Running in raw diagnostic mode."));
  } else {
    Serial.print(F("[OK] Using calibration factor: "));
    Serial.print(calibrationFactor, 4);
    Serial.println(F(" counts/g"));
  }

  lastSampleMs = millis();
}

void loop() {
  unsigned long now = millis();
  handleSerialCommands();
  sampleAndPrint(now);
}
