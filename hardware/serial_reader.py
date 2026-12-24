"""USB Serial reader and parser for the Smart Food Waste Monitor ESP8266 firmware.

Parses the exact serial protocol emitted by:
  - firmware/waste_monitor/waste_monitor.ino (115200 baud, USB-only)
  - firmware/calibration/calibration.ino (115200 baud)

Supports automatic COM port detection, background non-blocking reading,
tare/calibration commands ('t', 'c', 'h'), separate valid-weight freshness
tracking, safe port cleanup, and CSV export.
"""

from __future__ import annotations

import io
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd
import serial
from serial.tools import list_ports

DEFAULT_BAUDRATE = 115200
DEFAULT_STALE_TIMEOUT_S = 5.0
MAX_HISTORY_POINTS = 600
MAX_LOG_LINES = 50
STABILITY_WINDOW_SAMPLES = 3
STABILITY_TOLERANCE_G = 15.0
MAX_PREDICTION_RANGE_KG = 2.5

# Exact regex patterns matching firmware Serial.print output
_RE_WASTE_MONITOR_WEIGHT = re.compile(
    r"^Net Weight:\s*([-+]?\d+(?:\.\d+)?)\s*g$"
)
_RE_CALIBRATION_WEIGHT = re.compile(
    r"^Weight:\s*([-+]?\d+(?:\.\d+)?)\s*g\s*\|\s*"
    r"Calibration Factor:\s*([-+]?\d+(?:\.\d+)?)\s*counts/g\s*\|\s*"
    r"Raw Net:\s*([-+]?\d+(?:\.\d+)?)$"
)
_RE_DIAG_UNCALIBRATED = re.compile(
    r"^\[DIAGNOSTIC - UNCALIBRATED\]\s*Raw Avg:\s*([-+]?\d+(?:\.\d+)?)\s*\|\s*"
    r"Raw Net:\s*([-+]?\d+(?:\.\d+)?)\s*counts"
)
_RE_CAL_UNCALIBRATED = re.compile(
    r"^\[UNCALIBRATED\]\s*Raw Net:\s*([-+]?\d+(?:\.\d+)?)\s*counts"
)
_RE_NOT_TARED = re.compile(
    r"^\[NOT TARED\]\s*Raw Avg:\s*([-+]?\d+(?:\.\d+)?)\s*counts"
)
_RE_CAL_FACTOR = re.compile(
    r"^\[CAL\]\s*Calculated calibration factor \(counts/g\):\s*([-+]?\d+(?:\.\d+)?)$"
)
_RE_OK_CAL_FACTOR = re.compile(
    r"^\[OK\]\s*Using calibration factor:\s*([-+]?\d+(?:\.\d+)?)\s*counts/g$"
)


@dataclass(frozen=True)
class SerialReading:
    """Structured result from parsing a single firmware serial line."""

    raw_line: str
    status: str  # calibrated, uncalibrated, not_tared, sensor_error, cal_factor, cal_rejected, tared, info, unknown
    weight_g: float | None = None
    weight_kg: float | None = None
    raw_avg: float | None = None
    raw_net: float | None = None
    calibration_factor: float | None = None
    message: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def parse_serial_line(line: str) -> SerialReading:
    """Parse a single line from the ESP8266 firmware serial output."""
    text = line.strip()
    if not text:
        return SerialReading(raw_line=line, status="empty")

    if match := _RE_WASTE_MONITOR_WEIGHT.match(text):
        weight_g = float(match.group(1))
        return SerialReading(
            raw_line=text,
            status="calibrated",
            weight_g=weight_g,
            weight_kg=round(weight_g / 1000.0, 4),
            message="Calibrated reading received",
        )

    if match := _RE_CALIBRATION_WEIGHT.match(text):
        weight_g = float(match.group(1))
        cal_factor = float(match.group(2))
        raw_net = float(match.group(3))
        return SerialReading(
            raw_line=text,
            status="calibrated",
            weight_g=weight_g,
            weight_kg=round(weight_g / 1000.0, 4),
            calibration_factor=cal_factor,
            raw_net=raw_net,
            message="Calibrated reading received (calibration sketch)",
        )

    if match := _RE_DIAG_UNCALIBRATED.match(text):
        return SerialReading(
            raw_line=text,
            status="uncalibrated",
            raw_avg=float(match.group(1)),
            raw_net=float(match.group(2)),
            message="Calibration factor not configured (raw diagnostics only)",
        )

    if match := _RE_CAL_UNCALIBRATED.match(text):
        return SerialReading(
            raw_line=text,
            status="uncalibrated",
            raw_net=float(match.group(1)),
            message="Uncalibrated (place 1000 g weight and send 'c')",
        )

    if match := _RE_NOT_TARED.match(text):
        return SerialReading(
            raw_line=text,
            status="not_tared",
            raw_avg=float(match.group(1)),
            message="Scale not tared (send 't' with empty platform/bin)",
        )

    if match := _RE_CAL_FACTOR.match(text):
        return SerialReading(
            raw_line=text,
            status="cal_factor",
            calibration_factor=float(match.group(1)),
            message="Calibration factor updated",
        )

    if match := _RE_OK_CAL_FACTOR.match(text):
        return SerialReading(
            raw_line=text,
            status="info",
            calibration_factor=float(match.group(1)),
            message=text,
        )

    if text.startswith("[ERROR]"):
        return SerialReading(raw_line=text, status="sensor_error", message=text)

    if text.startswith("[CAL REJECTED]"):
        return SerialReading(raw_line=text, status="cal_rejected", message=text)

    if text.startswith("[TARE]"):
        return SerialReading(raw_line=text, status="tared", message=text)

    if text.startswith(("[WARN]", "[OK]", "[CAL]")):
        return SerialReading(raw_line=text, status="info", message=text)

    return SerialReading(raw_line=text, status="unknown", message=text)


def list_serial_ports() -> list[dict[str, str]]:
    """Return available COM/serial ports sorted by device name."""
    ports = list_ports.comports()
    result = [
        {
            "device": str(port.device),
            "description": str(port.description or ""),
            "hwid": str(port.hwid or ""),
        }
        for port in ports
    ]
    return sorted(result, key=lambda item: item["device"])


class SerialMonitorManager:
    """Thread-safe manager for continuous ESP8266 USB serial monitoring."""

    def __init__(
        self,
        serial_factory: Callable[..., Any] = serial.Serial,
        stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
        max_history: int = MAX_HISTORY_POINTS,
    ) -> None:
        self._serial_factory = serial_factory
        self._stale_timeout_s = stale_timeout_s
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ser: Any = None

        self._port: str | None = None
        self._baudrate: int = DEFAULT_BAUDRATE
        self._connected: bool = False
        self._sensor_status: str = "disconnected"
        self._last_error: str | None = None

        # Separate timestamps: general serial activity vs last valid calibrated weight
        self._last_message_monotonic: float | None = None
        self._last_weight_monotonic: float | None = None
        self._last_updated_utc: datetime | None = None

        self._latest_weight_g: float | None = None
        self._latest_weight_kg: float | None = None
        self._latest_raw_avg: float | None = None
        self._latest_raw_net: float | None = None
        self._calibration_factor: float | None = None

        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._raw_logs: deque[str] = deque(maxlen=MAX_LOG_LINES)

    def _invalidate_live_weight_locked(self) -> None:
        """Clear current live weight and freshness timestamp (caller holds lock)."""
        self._latest_weight_g = None
        self._latest_weight_kg = None
        self._last_weight_monotonic = None

    def connect(self, port: str, baudrate: int = DEFAULT_BAUDRATE) -> None:
        """Open the serial port and start the background reader thread."""
        if not port:
            raise ValueError("A serial port name must be provided.")

        self.disconnect()

        ser = self._serial_factory(port=port, baudrate=baudrate, timeout=0.5)
        try:
            with self._lock:
                self._ser = ser
                self._port = port
                self._baudrate = baudrate
                self._connected = True
                self._sensor_status = "connecting"
                self._last_error = None
                self._last_message_monotonic = time.monotonic()
                self._last_updated_utc = datetime.now(timezone.utc)
                self._invalidate_live_weight_locked()
                self._stop_event.clear()

                self._thread = threading.Thread(
                    target=self._reader_loop,
                    name=f"SerialReader-{port}",
                    daemon=True,
                )
                self._thread.start()
        except Exception as exc:
            try:
                ser.close()
            except Exception:
                pass
            with self._lock:
                self._ser = None
                self._connected = False
                self._sensor_status = "disconnected"
                self._last_error = f"Connection failed: {exc}"
                self._invalidate_live_weight_locked()
            raise

    def disconnect(self) -> None:
        """Stop the reader thread and close the serial port cleanly."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
            self._connected = False
            self._sensor_status = "disconnected"
            self._invalidate_live_weight_locked()

    def send_command(self, command: str) -> bool:
        """Send a single-character firmware command ('t', 'c', or 'h')."""
        cmd = command.strip()
        if cmd not in {"t", "T", "c", "C", "h", "H"}:
            raise ValueError(f"Unsupported firmware command: {command!r}")

        with self._lock:
            if not self._connected or self._ser is None:
                return False
            try:
                self._ser.write(f"{cmd}\n".encode("ascii"))
                self._ser.flush()
                return True
            except Exception as exc:
                self._last_error = f"Serial write failed: {exc}"
                return False

    def clear_history(self) -> None:
        """Clear recorded weight history and log lines."""
        with self._lock:
            self._history.clear()
            self._raw_logs.clear()

    def _reader_loop(self) -> None:
        """Continuously read and parse lines until stopped or disconnected."""
        while not self._stop_event.is_set():
            with self._lock:
                ser = self._ser
                if not self._connected or ser is None:
                    break

            try:
                raw_bytes = ser.readline()
            except Exception as exc:
                with self._lock:
                    if self._ser is not None:
                        try:
                            self._ser.close()
                        except Exception:
                            pass
                        self._ser = None
                    self._connected = False
                    self._sensor_status = "disconnected"
                    self._last_error = f"Serial connection lost: {exc}"
                    self._invalidate_live_weight_locked()
                break

            if not raw_bytes:
                continue

            line = raw_bytes.decode("utf-8", errors="replace").strip()
            if not line:
                continue

            self.ingest_line(line)

    def ingest_line(self, line: str) -> SerialReading:
        """Parse a received serial line and update thread-safe state."""
        reading = parse_serial_line(line)
        now_mono = time.monotonic()
        now_utc = reading.timestamp

        with self._lock:
            self._raw_logs.append(f"[{now_utc.strftime('%H:%M:%S')}] {reading.raw_line}")
            self._last_message_monotonic = now_mono
            self._last_updated_utc = now_utc

            if reading.status == "calibrated":
                self._sensor_status = "ok"
                self._latest_weight_g = reading.weight_g
                self._latest_weight_kg = reading.weight_kg
                self._last_weight_monotonic = now_mono
                if reading.raw_net is not None:
                    self._latest_raw_net = reading.raw_net
                if reading.calibration_factor is not None:
                    self._calibration_factor = reading.calibration_factor
                self._last_error = None
                self._history.append(
                    {
                        "timestamp": now_utc.isoformat(),
                        "weight_g": reading.weight_g,
                        "weight_kg": reading.weight_kg,
                        "port": self._port or "",
                        "data_source": "hardware_serial",
                    }
                )
            elif reading.status == "uncalibrated":
                self._sensor_status = "uncalibrated"
                self._invalidate_live_weight_locked()
                if reading.raw_avg is not None:
                    self._latest_raw_avg = reading.raw_avg
                if reading.raw_net is not None:
                    self._latest_raw_net = reading.raw_net
            elif reading.status == "not_tared":
                self._sensor_status = "not_tared"
                self._invalidate_live_weight_locked()
                if reading.raw_avg is not None:
                    self._latest_raw_avg = reading.raw_avg
            elif reading.status == "tared":
                self._invalidate_live_weight_locked()
            elif reading.status == "cal_factor":
                self._invalidate_live_weight_locked()
                if reading.calibration_factor is not None:
                    self._calibration_factor = reading.calibration_factor
            elif reading.status in {"sensor_error", "cal_rejected"}:
                self._sensor_status = "sensor_error"
                self._last_error = reading.message
                self._invalidate_live_weight_locked()
            elif reading.status == "info":
                if reading.calibration_factor is not None:
                    self._calibration_factor = reading.calibration_factor
            # Note: "info" and "unknown" lines never refresh _last_weight_monotonic

        return reading

    def get_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of current hardware monitor state."""
        with self._lock:
            now_mono = time.monotonic()
            is_stale = False
            if self._connected:
                if self._last_weight_monotonic is not None:
                    is_stale = (now_mono - self._last_weight_monotonic) > self._stale_timeout_s
                elif self._last_message_monotonic is not None:
                    is_stale = (now_mono - self._last_message_monotonic) > self._stale_timeout_s

            effective_status = self._sensor_status
            if self._connected and is_stale:
                effective_status = "stale"

            fresh_weight_g = None if is_stale else self._latest_weight_g
            fresh_weight_kg = None if is_stale else self._latest_weight_kg

            weight_spread_g: float | None = None
            is_weight_stable = False
            if (
                self._connected
                and not is_stale
                and effective_status == "ok"
                and fresh_weight_g is not None
                and len(self._history) >= STABILITY_WINDOW_SAMPLES
            ):
                recent = [
                    float(item["weight_g"])
                    for item in list(self._history)[-STABILITY_WINDOW_SAMPLES:]
                ]
                weight_spread_g = round(max(recent) - min(recent), 2)
                is_weight_stable = weight_spread_g <= STABILITY_TOLERANCE_G

            outside_prediction_range = (
                fresh_weight_kg is not None
                and fresh_weight_kg > MAX_PREDICTION_RANGE_KG
            )

            return {
                "connected": self._connected,
                "port": self._port,
                "baudrate": self._baudrate,
                "sensor_status": effective_status,
                "is_stale": is_stale,
                "is_weight_stable": is_weight_stable,
                "weight_spread_g": weight_spread_g,
                "outside_prediction_range": outside_prediction_range,
                "latest_weight_g": fresh_weight_g,
                "latest_weight_kg": fresh_weight_kg,
                "latest_raw_avg": self._latest_raw_avg,
                "latest_raw_net": self._latest_raw_net,
                "calibration_factor": self._calibration_factor,
                "last_error": self._last_error,
                "last_updated_utc": (
                    self._last_updated_utc.isoformat() if self._last_updated_utc else None
                ),
                "history": list(self._history),
                "raw_logs": list(self._raw_logs),
            }

    def export_history_csv(self) -> str:
        """Export recorded live calibrated readings as a CSV string."""
        with self._lock:
            rows = list(self._history)

        columns = ["timestamp", "weight_g", "weight_kg", "port", "data_source"]
        df = pd.DataFrame(rows, columns=columns)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue()
