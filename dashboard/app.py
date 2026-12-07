"""Local Streamlit Dashboard for the Smart Food Waste Monitor.

Two clearly separated sections:
  1. LIVE FOOD WASTE MONITORING (Real USB Serial Hardware Data)
  2. ML FOOD WASTE PREDICTION (Simulated Canteen Dataset Only)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hardware.serial_reader import (  # noqa: E402
    DEFAULT_BAUDRATE,
    SerialMonitorManager,
    list_serial_ports,
)
from ml import config  # noqa: E402
from ml.features import build_lag_features, infer_next_meal_slot  # noqa: E402
from ml.train_predict import (  # noqa: E402
    load_dataset,
    predict_next_meal,
    split_dataset,
    train_and_evaluate,
)

st.set_page_config(
    page_title="Smart Food Waste Monitor",
    page_icon="♻️",
    layout="wide",
)


def _get_serial_manager() -> SerialMonitorManager:
    """Retrieve or initialize the singleton SerialMonitorManager in session_state."""
    if "serial_manager" not in st.session_state:
        st.session_state.serial_manager = SerialMonitorManager()
    return st.session_state.serial_manager


@st.cache_resource
def _load_ml_artifacts() -> dict[str, object]:
    """Load simulated dataset, train all four models once, and cache results."""
    df = load_dataset(config.SIMULATED_DATASET_PATH)
    featured_df = build_lag_features(df)
    warmup_df, train_df, test_df = split_dataset(featured_df)
    metrics_df, predictions_df, fitted_models, best_model_name = train_and_evaluate(
        train_df, test_df, seed=config.RANDOM_SEED
    )
    return {
        "df": df,
        "warmup_rows": len(warmup_df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "metrics_df": metrics_df,
        "predictions_df": predictions_df,
        "fitted_models": fitted_models,
        "best_model_name": best_model_name,
    }


def _render_status_badge(connected: bool, sensor_status: str, is_stale: bool) -> None:
    """Display clear connection and sensor health status."""
    if not connected:
        st.error("Connection Status: **Disconnected** — Select a COM port and click Connect.")
    elif is_stale or sensor_status == "stale":
        st.warning(
            "Sensor Status: **Stale** — Connected, but no serial reading received in the last 5 seconds."
        )
    elif sensor_status == "ok":
        st.success("Sensor Status: **Connected & Calibrated (Live)**")
    elif sensor_status == "uncalibrated":
        st.warning(
            "Sensor Status: **Uncalibrated** — Displaying raw diagnostic counts only. "
            "Calibrate or set `SECRET_CALIBRATION_FACTOR` in `secrets.h`."
        )
    elif sensor_status == "not_tared":
        st.warning("Sensor Status: **Not Tared** — Empty the platform/bin and click **Tare ('t')**.")
    elif sensor_status == "sensor_error":
        st.error("Sensor Status: **HX711 Timeout / Error** — Check 3.3V, GND, D5, and D6 wiring.")
    else:
        st.info("Connection Status: **Connected** — Waiting for first reading from ESP8266...")


@st.fragment(run_every=1.0)
def _render_live_telemetry_fragment(manager: SerialMonitorManager) -> None:
    """Auto-refreshing live hardware telemetry without reopening the serial port."""
    snap = manager.get_snapshot()

    _render_status_badge(
        connected=snap["connected"],
        sensor_status=snap["sensor_status"],
        is_stale=snap["is_stale"],
    )

    if snap["last_error"]:
        st.caption(f"Last hardware message: `{snap['last_error']}`")

    # Live weight metrics (strictly "--" when disconnected, stale, or invalid)
    valid_live = (
        snap["connected"]
        and snap["sensor_status"] == "ok"
        and not snap["is_stale"]
        and snap["latest_weight_g"] is not None
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Live Net Weight (g)",
        f"{snap['latest_weight_g']:.1f} g" if valid_live else "--",
    )
    m2.metric(
        "Live Net Weight (kg)",
        f"{snap['latest_weight_kg']:.3f} kg" if valid_live else "--",
    )
    m3.metric(
        "Calibration Factor",
        f"{snap['calibration_factor']:.2f} counts/g"
        if snap["calibration_factor"] is not None
        else "From firmware",
    )
    m4.metric(
        "Recorded Readings",
        str(len(snap["history"])),
    )

    # Live weight history graph
    st.subheader("Live Weight History (grams)")
    if snap["history"]:
        hist_df = pd.DataFrame(snap["history"])
        hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
        chart_df = hist_df.set_index("timestamp")[["weight_g"]]
        st.line_chart(chart_df, height=260)
    else:
        st.info("No calibrated live readings recorded yet.")

    # Raw sensor diagnostics
    with st.expander("Raw Sensor Diagnostics & Serial Log", expanded=False):
        d1, d2 = st.columns(2)
        d1.write(
            f"**Raw Average:** `{snap['latest_raw_avg']}`"
            if snap["latest_raw_avg"] is not None
            else "**Raw Average:** `--`"
        )
        d2.write(
            f"**Raw Net Counts:** `{snap['latest_raw_net']}`"
            if snap["latest_raw_net"] is not None
            else "**Raw Net Counts:** `--`"
        )
        if snap["raw_logs"]:
            st.code("\n".join(snap["raw_logs"][-20:]), language="text")
        else:
            st.caption("No serial lines received yet.")

    # CSV Export
    csv_data = manager.export_history_csv()
    st.download_button(
        label="Export Live Readings (CSV)",
        data=csv_data,
        file_name="live_food_waste_readings.csv",
        mime="text/csv",
        disabled=len(snap["history"]) == 0,
    )


def render_live_monitoring_section() -> None:
    """Render Section 1: LIVE FOOD WASTE MONITORING (USB Serial Hardware)."""
    st.header("1. LIVE FOOD WASTE MONITORING")
    st.info(
        "**LIVE HARDWARE DATA (USB Serial — NodeMCU ESP8266 + HX711).** "
        "Completely separate from the simulated ML dataset."
    )

    manager = _get_serial_manager()
    snap = manager.get_snapshot()

    # COM port detection & connection controls
    ports = list_serial_ports()
    port_options = [p["device"] for p in ports]
    port_labels = {
        p["device"]: f"{p['device']} — {p['description']}" if p["description"] else p["device"]
        for p in ports
    }

    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    with c1:
        if port_options:
            default_idx = 0
            if snap["port"] in port_options:
                default_idx = port_options.index(snap["port"])
            selected_port = st.selectbox(
                "Detected COM Port",
                options=port_options,
                index=default_idx,
                format_func=lambda d: port_labels.get(d, d),
                disabled=snap["connected"],
            )
        else:
            selected_port = None
            st.warning("No COM ports detected. Connect the NodeMCU via USB and click Refresh.")
    with c2:
        st.write("")
        st.write("")
        if st.button("Refresh Ports", use_container_width=True):
            st.rerun()
    with c3:
        st.write("")
        st.write("")
        if st.button(
            "Connect",
            type="primary",
            use_container_width=True,
            disabled=snap["connected"] or selected_port is None,
        ):
            try:
                manager.connect(selected_port, baudrate=DEFAULT_BAUDRATE)
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to connect to {selected_port}: {exc}")
    with c4:
        st.write("")
        st.write("")
        if st.button(
            "Disconnect",
            use_container_width=True,
            disabled=not snap["connected"],
        ):
            manager.disconnect()
            st.rerun()

    # Tare & Calibration controls
    st.subheader("Scale Controls")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Tare ('t')", use_container_width=True, disabled=not snap["connected"]):
            if not manager.send_command("t"):
                st.error("Failed to send tare command.")
    with b2:
        if st.button(
            "Calibrate 1000 g ('c')",
            use_container_width=True,
            disabled=not snap["connected"],
            help="Use when running calibration.ino with a 1000 g weight on the platform.",
        ):
            if not manager.send_command("c"):
                st.error("Failed to send calibration command.")
    with b3:
        if st.button("Help ('h')", use_container_width=True, disabled=not snap["connected"]):
            manager.send_command("h")
    with b4:
        if st.button("Clear Graph History", use_container_width=True):
            manager.clear_history()
            st.rerun()

    _render_live_telemetry_fragment(manager)


def render_ml_prediction_section() -> None:
    """Render Section 2: ML FOOD WASTE PREDICTION (Simulated Dataset Only)."""
    st.header("2. ML FOOD WASTE PREDICTION")
    st.warning(
        "**SIMULATED DATA ONLY — Not Real Canteen Measurements.** "
        "All dataset rows, model metrics, and next-meal predictions below are "
        "generated from `data/food_waste_simulated.csv`."
    )

    if not config.SIMULATED_DATASET_PATH.exists():
        st.error(
            f"Simulated dataset not found at `{config.SIMULATED_DATASET_PATH}`. "
            "Run `python ml/generate_dataset.py` first."
        )
        return

    ml_data = _load_ml_artifacts()
    df: pd.DataFrame = ml_data["df"]  # type: ignore[assignment]
    metrics_df: pd.DataFrame = ml_data["metrics_df"]  # type: ignore[assignment]
    fitted_models: dict = ml_data["fitted_models"]  # type: ignore[assignment]
    best_model_name: str = str(ml_data["best_model_name"])

    # Dataset Overview
    st.subheader("Simulated Dataset Overview")
    waste_pct = (df["food_wasted_kg"] / df["food_prepared_kg"]) * 100.0
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Total Rows", f"{len(df)} (60 days × 3 meals)")
    o2.metric("Mean Attendance", f"{df['students_served'].mean():.1f} students")
    o3.metric("Mean Prepared", f"{df['food_prepared_kg'].mean():.2f} kg")
    o4.metric("Mean Waste", f"{df['food_wasted_kg'].mean():.2f} kg ({waste_pct.mean():.1f}%)")

    with st.expander("Preview Simulated Dataset (First & Last 5 Rows)", expanded=False):
        st.dataframe(pd.concat([df.head(5), df.tail(5)]), use_container_width=True)

    # Model Comparison Table & Chart
    st.subheader("Model Comparison (Simulated Test Set: Days 51–60)")
    col_tbl, col_chart = st.columns([1.2, 1.0])

    with col_tbl:
        display_metrics = metrics_df.rename(
            columns={
                "model": "Model",
                "mae_kg": "MAE (kg)",
                "rmse_kg": "RMSE (kg)",
                "mae_improvement_vs_baseline_pct": "MAE Improvement vs Baseline (%)",
                "data_source": "Data Source",
            }
        )
        st.dataframe(display_metrics, use_container_width=True, hide_index=True)
        st.success(f"**Best-Performing Model (Lowest Test MAE):** {best_model_name}")
        st.caption(
            "Note: Due to the small 129-row training set, model selection uses the "
            "30-row test set (PRD Section 8.4–8.5). `students_served` is used as a proxy "
            "for expected attendance."
        )

    with col_chart:
        if config.MAE_CHART_PATH.exists():
            st.image(
                str(config.MAE_CHART_PATH),
                caption="MAE by model (simulated data)",
                use_container_width=True,
            )
        else:
            st.bar_chart(metrics_df.set_index("model")["mae_kg"])

    # Next-Meal Prediction Inputs
    st.subheader("Next-Meal Waste Prediction & Preparation Recommendation")
    next_date, default_weekday, default_meal = infer_next_meal_slot(df)
    same_slot_last_week = df[df["meal"] == default_meal].iloc[-config.WARMUP_DAYS]

    weekdays = [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    meals = list(config.MEALS)

    i1, i2, i3 = st.columns(3)
    with i1:
        selected_weekday = st.selectbox(
            "Weekday",
            options=weekdays,
            index=weekdays.index(default_weekday),
        )
    with i2:
        selected_meal = st.selectbox(
            "Meal",
            options=meals,
            index=meals.index(default_meal),
        )
    with i3:
        menu_options = [str(m["name"]) for m in config.MENUS_BY_MEAL[selected_meal]]
        default_menu = (
            str(same_slot_last_week["menu"])
            if selected_meal == default_meal
            and str(same_slot_last_week["menu"]) in menu_options
            else menu_options[0]
        )
        selected_menu = st.selectbox(
            "Menu",
            options=menu_options,
            index=menu_options.index(default_menu),
        )

    i4, i5 = st.columns(2)
    with i4:
        default_students = int(
            df[df["meal"] == selected_meal].iloc[-config.WARMUP_DAYS]["students_served"]
        )
        students_expected = st.number_input(
            "Expected Students",
            min_value=1,
            max_value=2000,
            value=default_students,
            step=5,
        )
    with i5:
        default_prepared = float(
            df[df["meal"] == selected_meal].iloc[-config.WARMUP_DAYS]["food_prepared_kg"]
        )
        planned_prepared_kg = st.number_input(
            "Planned Food Prepared (kg)",
            min_value=1.0,
            max_value=1000.0,
            value=round(default_prepared, 2),
            step=1.0,
        )

    if st.button("Predict Next-Meal Waste", type="primary") or "last_ml_prediction" not in st.session_state:
        st.session_state.last_ml_prediction = predict_next_meal(
            history_df=df,
            fitted_models=fitted_models,
            best_model_name=best_model_name,
            weekday=selected_weekday,
            meal=selected_meal,
            menu=selected_menu,
            students_expected=int(students_expected),
            planned_food_prepared_kg=float(planned_prepared_kg),
        )

    pred = st.session_state.last_ml_prediction
    planned_val = float(pred["next_meal"]["planned_food_prepared_kg"])
    rec_val = float(pred["recommended_preparation_kg"])
    delta_kg = round(rec_val - planned_val, 2)

    if delta_kg < 0:
        delta_text = f"Reduce by {abs(delta_kg):.2f} kg"
    elif delta_kg > 0:
        delta_text = f"Increase by {delta_kg:.2f} kg"
    else:
        delta_text = "No change (0.00 kg)"

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Predicted Waste", f"{pred['predicted_waste_kg']:.2f} kg")
    r2.metric("Estimated Consumption", f"{pred['estimated_consumption_kg']:.2f} kg")
    r3.metric("Recommended Preparation (+5%)", f"{rec_val:.2f} kg")
    r4.metric("Suggested Adjustment", delta_text, delta=f"{delta_kg:+.2f} kg")

    st.caption(
        f"Advisory only ({pred['banner']}). Next slot after dataset: {next_date} "
        f"| Model used: {pred['best_model']}."
    )


def main() -> None:
    st.title("Smart Food Waste Monitor")
    st.caption("College Canteen IoT Weighing Prototype & Simulated ML Waste Predictor (SDG 12.3)")

    tab_live, tab_ml = st.tabs(
        [
            "LIVE FOOD WASTE MONITORING (Hardware)",
            "ML FOOD WASTE PREDICTION (Simulated Data)",
        ]
    )

    with tab_live:
        render_live_monitoring_section()

    with tab_ml:
        render_ml_prediction_section()


if __name__ == "__main__":
    main()
