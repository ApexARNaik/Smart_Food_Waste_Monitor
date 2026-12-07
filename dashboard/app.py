"""Functional Local Streamlit Dashboard for the Smart Food Waste Monitor.

Provides two clearly separated operational views:
  1. Live Hardware Monitoring (USB Serial from NodeMCU ESP8266 + HX711)
  2. ML Food Waste Prediction (Simulated Canteen Dataset Only)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stDecoration"] {display: none;}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1.5rem;
    max-width: 1360px;
}

.app-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.app-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.2;
}
.app-subtitle {
    font-size: 0.9rem;
    color: #475569;
    margin: 0.2rem 0 0 0;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid;
}
.pill-connected {
    background: #ECFDF5;
    color: #065F46;
    border-color: #A7F3D0;
}
.pill-warn {
    background: #FFFBEB;
    color: #92400E;
    border-color: #FDE68A;
}
.pill-disconnected {
    background: #F1F5F9;
    color: #475569;
    border-color: #CBD5E1;
}
.section-tag {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.22rem 0.6rem;
    border-radius: 6px;
    margin-bottom: 0.75rem;
}
.tag-hardware {
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
}
.tag-simulated {
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #CBD5E1;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
div[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    white-space: normal !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.5rem !important;
}
</style>
"""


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


def _format_connection_pill(snap: dict) -> tuple[str, str]:
    """Return (css_class, text) for the compact header connection indicator."""
    if not snap["connected"]:
        return "pill-disconnected", "Hardware: Disconnected"
    if snap["is_stale"] or snap["sensor_status"] == "stale":
        return "pill-warn", f"Hardware: Stale ({snap['port']})"
    if snap["sensor_status"] == "ok":
        return "pill-connected", f"Hardware: Connected ({snap['port']})"
    return "pill-warn", f"Hardware: {snap['sensor_status'].replace('_', ' ').title()} ({snap['port']})"


def _format_sensor_status_label(snap: dict) -> tuple[str, str]:
    """Return (sensor_status_text, calibration_status_text)."""
    if not snap["connected"]:
        return "Disconnected", "Unknown (disconnected)"
    status = snap["sensor_status"]
    if snap["is_stale"] or status == "stale":
        sensor_txt = "Stale (>5 s)"
    elif status == "ok":
        sensor_txt = "Live & Valid"
    elif status == "uncalibrated":
        sensor_txt = "Uncalibrated"
    elif status == "not_tared":
        sensor_txt = "Not Tared"
    elif status == "sensor_error":
        sensor_txt = "HX711 Timeout / Error"
    else:
        sensor_txt = "Waiting for Data"

    if status == "uncalibrated":
        cal_txt = "Not Configured"
    elif snap["calibration_factor"] is not None:
        cal_txt = f"{snap['calibration_factor']:.2f} counts/g"
    else:
        cal_txt = "Configured (Firmware)"

    return sensor_txt, cal_txt


def _render_sidebar(manager: SerialMonitorManager) -> None:
    """Render compact hardware controls and CSV export in the sidebar."""
    snap = manager.get_snapshot()

    with st.sidebar:
        st.subheader("Hardware Connection")
        ports = list_serial_ports()
        port_options = [p["device"] for p in ports]
        port_labels = {
            p["device"]: f"{p['device']} — {p['description']}" if p["description"] else p["device"]
            for p in ports
        }

        if port_options:
            default_idx = port_options.index(snap["port"]) if snap["port"] in port_options else 0
            selected_port = st.selectbox(
                "COM Port",
                options=port_options,
                index=default_idx,
                format_func=lambda d: port_labels.get(d, d),
                disabled=snap["connected"],
            )
        else:
            selected_port = None
            st.caption("No COM ports detected. Connect NodeMCU via USB.")

        col_ref, col_conn = st.columns(2)
        with col_ref:
            if st.button("Refresh", use_container_width=True):
                st.rerun()
        with col_conn:
            if not snap["connected"]:
                if st.button(
                    "Connect",
                    type="primary",
                    use_container_width=True,
                    disabled=selected_port is None,
                ):
                    try:
                        manager.connect(selected_port, baudrate=DEFAULT_BAUDRATE)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Connection failed: {exc}")
            else:
                if st.button("Disconnect", use_container_width=True):
                    manager.disconnect()
                    st.rerun()

        st.divider()
        st.subheader("Scale Controls")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Tare ('t')", use_container_width=True, disabled=not snap["connected"]):
                if not manager.send_command("t"):
                    st.error("Failed to send tare command.")
        with c2:
            if st.button(
                "Calibrate 1 kg ('c')",
                use_container_width=True,
                disabled=not snap["connected"],
                help="Tare first ('t'), place a 1000 g weight on the platform, then click.",
            ):
                if not manager.send_command("c"):
                    st.error("Failed to send calibration command.")

        c3, c4 = st.columns(2)
        with c3:
            if st.button("Help ('h')", use_container_width=True, disabled=not snap["connected"]):
                manager.send_command("h")
        with c4:
            if st.button("Clear History", use_container_width=True):
                manager.clear_history()
                st.rerun()

        st.divider()
        st.subheader("Data Export")
        csv_data = manager.export_history_csv()
        st.download_button(
            label="Export Live CSV",
            data=csv_data,
            file_name="live_food_waste_readings.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=len(snap["history"]) == 0,
        )


def _plot_live_history(history: list[dict]) -> plt.Figure:
    """Render a clean Matplotlib line chart for live hardware readings."""
    hist_df = pd.DataFrame(history)
    hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])

    fig, ax = plt.subplots(figsize=(9, 3.2), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(
        hist_df["timestamp"],
        hist_df["weight_g"],
        color="#059669",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
    )
    ax.fill_between(
        hist_df["timestamp"],
        hist_df["weight_g"],
        color="#10B981",
        alpha=0.10,
    )
    ax.set_title("Live Food Waste Weight Over Time (Hardware Serial)", fontsize=11, fontweight="bold", color="#0F172A", loc="left")
    ax.set_ylabel("Weight (g)", fontsize=9.5, color="#334155")
    ax.grid(axis="y", linestyle="--", color="#E2E8F0", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=8.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _plot_model_comparison(metrics_df: pd.DataFrame) -> plt.Figure:
    """Render a clean horizontal/vertical bar chart of MAE by model."""
    fig, ax = plt.subplots(figsize=(6.2, 3.4), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    best_idx = int(metrics_df["mae_kg"].idxmin())
    colors = [
        "#059669" if idx == best_idx else "#94A3B8"
        for idx in metrics_df.index
    ]

    bars = ax.bar(
        metrics_df["model"],
        metrics_df["mae_kg"],
        color=colors,
        width=0.55,
        edgecolor="none",
    )
    ax.set_title("MAE by Model", fontsize=11, fontweight="bold", color="#0F172A", loc="left")
    ax.set_ylabel("MAE (kg)", fontsize=9.5, color="#334155")
    ax.set_ylim(0, max(metrics_df["mae_kg"]) * 1.22)
    ax.grid(axis="y", linestyle="--", color="#E2E8F0", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=8.5)
    plt.xticks(rotation=12, ha="right")

    for bar, val in zip(bars, metrics_df["mae_kg"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(metrics_df["mae_kg"]) * 0.025,
            f"{val:.2f} kg",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1E293B",
        )

    fig.tight_layout()
    return fig


@st.fragment(run_every=1.0)
def _render_live_monitoring_fragment(manager: SerialMonitorManager) -> None:
    """Auto-refreshing live hardware telemetry without reopening the serial port."""
    snap = manager.get_snapshot()

    st.markdown(
        '<span class="section-tag tag-hardware">Live Hardware Data · USB Serial (115200 baud)</span>',
        unsafe_allow_html=True,
    )

    valid_live = (
        snap["connected"]
        and snap["sensor_status"] == "ok"
        and not snap["is_stale"]
        and snap["latest_weight_g"] is not None
    )
    sensor_txt, cal_txt = _format_sensor_status_label(snap)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Current Food Waste (g)",
        f"{snap['latest_weight_g']:.1f} g" if valid_live else "--",
    )
    m2.metric(
        "Current Food Waste (kg)",
        f"{snap['latest_weight_kg']:.3f} kg" if valid_live else "--",
    )
    m3.metric("Sensor Connection Status", sensor_txt)
    m4.metric("Calibration Status", cal_txt)

    if not snap["connected"]:
        st.info("Connect the NodeMCU ESP8266 via USB and select its COM port in the sidebar.")
    elif snap["is_stale"] or snap["sensor_status"] == "stale":
        st.warning("No valid weight reading received in the last 5 seconds. Old readings are hidden.")
    elif snap["sensor_status"] == "uncalibrated":
        st.warning("Scale is uncalibrated. Place a 1000 g weight and click Calibrate 1 kg ('c') in the sidebar.")
    elif snap["sensor_status"] == "not_tared":
        st.warning("Scale is not tared. Empty the bin/platform and click Tare ('t') in the sidebar.")
    elif snap["sensor_status"] == "sensor_error":
        st.error(f"Sensor error: {snap['last_error'] or 'HX711 timeout'}")

    if snap["history"]:
        fig = _plot_live_history(snap["history"])
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.caption("Live weight history chart will appear once calibrated readings arrive.")

    with st.expander("Raw Sensor Diagnostics & Serial Log", expanded=False):
        d1, d2, d3 = st.columns(3)
        d1.write(f"**Raw Average:** `{snap['latest_raw_avg'] if snap['latest_raw_avg'] is not None else '--'}`")
        d2.write(f"**Raw Net Counts:** `{snap['latest_raw_net'] if snap['latest_raw_net'] is not None else '--'}`")
        d3.write(f"**Last Update (UTC):** `{snap['last_updated_utc'] or '--'}`")
        if snap["raw_logs"]:
            st.code("\n".join(snap["raw_logs"][-20:]), language="text")
        else:
            st.caption("No serial messages received yet.")


def render_ml_prediction_section() -> None:
    """Render ML Food Waste Prediction section (Simulated Data Only)."""
    st.markdown(
        '<span class="section-tag tag-simulated">ML Forecast · Historical Canteen Dataset</span>',
        unsafe_allow_html=True,
    )

    if not config.SIMULATED_DATASET_PATH.exists():
        st.error(
            f"Canteen dataset not found at `{config.SIMULATED_DATASET_PATH}`. "
            "Run `python ml/generate_dataset.py` first."
        )
        return

    ml_data = _load_ml_artifacts()
    df: pd.DataFrame = ml_data["df"]  # type: ignore[assignment]
    metrics_df: pd.DataFrame = ml_data["metrics_df"]  # type: ignore[assignment]
    fitted_models: dict = ml_data["fitted_models"]  # type: ignore[assignment]
    best_model_name: str = str(ml_data["best_model_name"])

    best_row = metrics_df[metrics_df["model"] == best_model_name].iloc[0]

    # Top ML model summary metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best-Performing Model", best_model_name)
    k2.metric("Model MAE", f"{best_row['mae_kg']:.2f} kg")
    k3.metric("Model RMSE", f"{best_row['rmse_kg']:.2f} kg")
    k4.metric(
        "Improvement vs Baseline",
        f"{best_row['mae_improvement_vs_baseline_pct']:+.2f}%",
    )

    # Compact next-meal inputs + model comparison chart side by side
    col_inputs, col_chart = st.columns([1.05, 1.0])

    with col_inputs:
        st.subheader("Next-Meal Preparation Planner")
        next_date, default_weekday, default_meal = infer_next_meal_slot(df)
        same_slot_last_week = df[df["meal"] == default_meal].iloc[-config.WARMUP_DAYS]

        menu_options = [str(m["name"]) for m in config.MENUS_BY_MEAL[default_meal]]
        default_menu = (
            str(same_slot_last_week["menu"])
            if str(same_slot_last_week["menu"]) in menu_options
            else menu_options[0]
        )

        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            st.text_input("Next Slot", value=f"{next_date} ({default_weekday})", disabled=True)
        with r1c2:
            st.text_input("Meal", value=default_meal.title(), disabled=True)
        with r1c3:
            selected_menu = st.selectbox(
                "Menu",
                options=menu_options,
                index=menu_options.index(default_menu),
            )

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            students_expected = st.number_input(
                "Expected Student Attendance",
                min_value=1,
                max_value=2000,
                value=int(same_slot_last_week["students_served"]),
                step=5,
            )
        with r2c2:
            planned_prepared_kg = st.number_input(
                "Planned Food Preparation (kg)",
                min_value=1.0,
                max_value=1000.0,
                value=round(float(same_slot_last_week["food_prepared_kg"]), 2),
                step=1.0,
            )

        if st.button("Predict Next-Meal Waste", type="primary") or "last_ml_prediction" not in st.session_state:
            st.session_state.last_ml_prediction = predict_next_meal(
                history_df=df,
                fitted_models=fitted_models,
                best_model_name=best_model_name,
                weekday=default_weekday,
                meal=default_meal,
                menu=selected_menu,
                students_expected=int(students_expected),
                planned_food_prepared_kg=float(planned_prepared_kg),
            )

    with col_chart:
        fig = _plot_model_comparison(metrics_df)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Prediction Output KPIs
    pred = st.session_state.last_ml_prediction
    planned_val = float(pred["next_meal"]["planned_food_prepared_kg"])
    rec_val = float(pred["recommended_preparation_kg"])
    reduction_kg = round(planned_val - rec_val, 2)
    reduction_pct = round((reduction_kg / planned_val) * 100.0, 2) if planned_val > 0 else 0.0

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Expected Attendance", f"{pred['next_meal']['students_expected']} students")
    p2.metric("Planned Preparation", f"{planned_val:.2f} kg")
    p3.metric("Predicted Waste", f"{pred['predicted_waste_kg']:.2f} kg")
    p4.metric("Recommended Prep (+5%)", f"{rec_val:.2f} kg")
    p5.metric(
        "Potential Reduction",
        f"{reduction_kg:+.2f} kg" if reduction_kg >= 0 else f"{reduction_kg:.2f} kg",
        delta=f"{reduction_pct:.1f}% vs planned",
    )

    # Expandable technical details & dataset preview
    with st.expander("Dataset Preview & Technical Evaluation Details", expanded=False):
        waste_pct = (df["food_wasted_kg"] / df["food_prepared_kg"]) * 100.0
        st.write(
            f"**Dataset:** {len(df)} records ({df['date'].min()} to {df['date'].max()}) | "
            f"Mean attendance: {df['students_served'].mean():.1f} | "
            f"Mean prepared: {df['food_prepared_kg'].mean():.2f} kg | "
            f"Mean waste: {df['food_wasted_kg'].mean():.2f} kg ({waste_pct.mean():.1f}%)"
        )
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
        st.caption(
            "Chronological split: 21 warm-up rows (days 1–7), 129 training rows (days 8–50), "
            "30 test rows (days 51–60). `students_served` is used as a proxy for expected attendance, "
            "and model selection uses test-set MAE/RMSE due to the small 129-row training set."
        )
        st.dataframe(pd.concat([df.head(5), df.tail(5)]), use_container_width=True)


def main() -> None:
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    manager = _get_serial_manager()
    _render_sidebar(manager)
    snap = manager.get_snapshot()
    pill_cls, pill_text = _format_connection_pill(snap)

    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <h1 class="app-title">Smart Food Waste Monitor</h1>
                <p class="app-subtitle">Intelligent Canteen Waste Monitoring &amp; Prediction</p>
            </div>
            <span class="status-pill {pill_cls}">{pill_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_ml = st.tabs(
        ["Live Hardware Monitoring", "ML Waste Prediction"]
    )

    with tab_live:
        _render_live_monitoring_fragment(manager)

    with tab_ml:
        render_ml_prediction_section()


if __name__ == "__main__":
    main()
