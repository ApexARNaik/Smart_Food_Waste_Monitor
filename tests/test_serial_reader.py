"""Automated tests for USB serial protocol parsing and SerialMonitorManager."""

from __future__ import annotations

import io
import time

import pandas as pd
import pytest

from hardware.serial_reader import SerialMonitorManager, parse_serial_line


def test_parse_waste_monitor_calibrated_weight() -> None:
    reading = parse_serial_line("Net Weight: 452.5 g")
    assert reading.status == "calibrated"
    assert reading.weight_g == pytest.approx(452.5)
    assert reading.weight_kg == pytest.approx(0.4525)


def test_parse_calibration_sketch_weight_and_negative_factor() -> None:
    reading = parse_serial_line(
        "Weight: 1000.0 g | Calibration Factor: -412.5000 counts/g | Raw Net: -412500.0"
    )
    assert reading.status == "calibrated"
    assert reading.weight_g == pytest.approx(1000.0)
    assert reading.weight_kg == pytest.approx(1.0)
    assert reading.calibration_factor == pytest.approx(-412.5)
    assert reading.raw_net == pytest.approx(-412500.0)


def test_parse_uncalibrated_not_tared_and_errors() -> None:
    diag = parse_serial_line(
        "[DIAGNOSTIC - UNCALIBRATED] Raw Avg: 12345.0 | Raw Net: 250.0 counts | ThingSpeak upload BLOCKED"
    )
    assert diag.status == "uncalibrated"
    assert diag.raw_avg == pytest.approx(12345.0)
    assert diag.raw_net == pytest.approx(250.0)
    assert diag.weight_g is None

    not_tared = parse_serial_line("[NOT TARED] Raw Avg: 9800.0 counts (empty platform and send 't' to tare)")
    assert not_tared.status == "not_tared"
    assert not_tared.raw_avg == pytest.approx(9800.0)

    err = parse_serial_line("[ERROR] HX711 timeout while reading 10 samples. Skipping reading.")
    assert err.status == "sensor_error"
    assert err.weight_g is None

    cal_factor = parse_serial_line("[CAL] Calculated calibration factor (counts/g): 385.1250")
    assert cal_factor.status == "cal_factor"
    assert cal_factor.calibration_factor == pytest.approx(385.125)

    unknown = parse_serial_line("garbled noise $$$")
    assert unknown.status == "unknown"
    assert unknown.weight_g is None


class _FakeSerial:
    """In-memory mock serial port for testing SerialMonitorManager."""

    def __init__(self, port: str, baudrate: int, timeout: float = 0.5) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.written: list[bytes] = []
        self.closed = False
        self._lines = [
            b"Net Weight: 120.0 g\n",
            b"Net Weight: 250.5 g\n",
        ]

    def readline(self) -> bytes:
        if self.closed:
            raise OSError("Port closed")
        if self._lines:
            return self._lines.pop(0)
        time.sleep(0.05)
        return b""

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_serial_manager_lifecycle_commands_and_export() -> None:
    fake_ports: list[_FakeSerial] = []

    def factory(port: str, baudrate: int, timeout: float = 0.5) -> _FakeSerial:
        ser = _FakeSerial(port=port, baudrate=baudrate, timeout=timeout)
        fake_ports.append(ser)
        return ser

    manager = SerialMonitorManager(serial_factory=factory, stale_timeout_s=5.0)
    manager.connect("COM99", baudrate=115200)

    # Allow background thread to consume the 2 queued lines
    time.sleep(0.15)
    snap = manager.get_snapshot()

    assert snap["connected"] is True
    assert snap["port"] == "COM99"
    assert snap["sensor_status"] == "ok"
    assert snap["latest_weight_g"] == pytest.approx(250.5)
    assert snap["latest_weight_kg"] == pytest.approx(0.2505)
    assert len(snap["history"]) == 2

    # Send tare and calibration commands
    assert manager.send_command("t") is True
    assert manager.send_command("c") is True
    assert fake_ports[0].written == [b"t\n", b"c\n"]

    with pytest.raises(ValueError, match="Unsupported"):
        manager.send_command("z")

    # Export CSV
    csv_text = manager.export_history_csv()
    exported = pd.read_csv(io.StringIO(csv_text))
    assert list(exported.columns) == ["timestamp", "weight_g", "weight_kg", "port", "data_source"]
    assert len(exported) == 2
    assert (exported["data_source"] == "hardware_serial").all()

    manager.disconnect()
    assert manager.get_snapshot()["connected"] is False
    assert fake_ports[0].closed is True


def test_serial_manager_stale_detection() -> None:
    manager = SerialMonitorManager(
        serial_factory=lambda port, baudrate, timeout=0.5: _FakeSerial(port, baudrate, timeout),
        stale_timeout_s=0.05,
    )
    manager.connect("COM88", baudrate=115200)
    time.sleep(0.2)
    snap = manager.get_snapshot()
    assert snap["connected"] is True
    assert snap["is_stale"] is True
    assert snap["sensor_status"] == "stale"
    manager.disconnect()
