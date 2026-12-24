"""Closed-Loop Smart Food Waste Monitor Dashboard.

Organized into four clean sections:
  - SECTION A: MEAL PLANNER (Pre-meal recommendation & session start)
  - SECTION B: LIVE WASTE MONITOR (USB Serial ESP8266 + HX711 & meal finalization)
  - SECTION C: FEEDBACK AND LEARNING (Error analysis, feedback update, retraining)
  - SECTION D: HISTORY AND ANALYTICS (Real session trends, model history, CSV export)
"""

from __future__ import annotations

import sys
from datetime import date, datetime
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
from ml.feedback import (  # noqa: E402
    build_combined_training_dataframe,
    finalize_meal_session,
    get_feedback_cons_per_person,
    retrain_candidate_models,
    rollback_model,
    validate_finalization,
)
from ml.train_predict import load_trained_models, recommend_preparation  # noqa: E402
from storage import database  # noqa: E402

st.set_page_config(
    page_title="Smart Food Waste Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_CUSTOM_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stDecoration"] {display: none;}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 1.5rem;
    max-width: 1380px;
}

.app-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #059669;
    border-radius: 12px;
    padding: 0.9rem 1.35rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.app-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
}
.app-subtitle {
    font-size: 0.88rem;
    color: #475569;
    margin: 0.15rem 0 0 0;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    font-size: 0.8rem;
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
.tag-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.2rem 0.58rem;
    border-radius: 6px;
    margin-bottom: 0.65rem;
}
.tag-real {
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
}
.tag-sim {
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #CBD5E1;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
div[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    white-space: normal !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
}
</style>
"""


def _get_serial_manager() -> SerialMonitorManager:
    if "serial_manager" not in st.session_state:
        st.session_state.serial_manager = SerialMonitorManager()
    return st.session_state.serial_manager


def _ensure_bootstrap_registry_in_db() -> None:
    """Ensure the initial bootstrap model is recorded in SQLite model_history."""
    database.init_db(config.DB_PATH)
    hist = database.get_model_history(config.DB_PATH)
    if hist.empty and config.MODEL_REGISTRY_PATH.exists():
        _, _, reg = load_trained_models(config.MODELS_DIR)
        database.record_model_history(
            model_version=str(reg["model_version"]),
            training_timestamp=str(reg["training_timestamp"]),
            model_type=f"{reg['consumption_model']['best_name']} + {reg['waste_model']['best_name']}",
            training_record_count=int(reg["simulated_record_count"]),
            simulated_record_count=int(reg["simulated_record_count"]),
            real_record_count=int(reg.get("real_record_count", 0)),
            validation_mae=float(reg["waste_model"]["val_mae_kg"]),
            validation_rmse=float(reg["waste_model"]["val_rmse_kg"]),
            validation_r2=float(reg["waste_model"]["val_r2"]),
            promotion_status="active",
            db_path=config.DB_PATH,
        )


def _format_connection_pill(snap: dict) -> tuple[str, str]:
    if not snap["connected"]:
        return "pill-disconnected", "Hardware: Disconnected"
    if snap["is_stale"] or snap["sensor_status"] == "stale":
        return "pill-warn", f"Hardware: Stale ({snap['port']})"
    if snap["sensor_status"] == "ok":
        return "pill-connected", f"Hardware: Connected ({snap['port']})"
    return "pill-warn", f"Hardware: {snap['sensor_status']} ({snap['port']})"


# ============================================================================
# SECTION A: MEAL PLANNER
# ============================================================================
def render_meal_planner() -> None:
    st.markdown(
        '<span class="tag-badge tag-sim">ML Recommendation · Trained on Small-Scale Bootstrap + Real Feedback</span>',
        unsafe_allow_html=True,
    )
    st.subheader("Section A: Meal Planner")

    cons_model, waste_model, registry = load_trained_models(config.MODELS_DIR)
    history_df = build_combined_training_dataframe()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        selected_date = st.date_input("Date", value=date.today(), key="planner_date")
    with c2:
        meal_type = st.selectbox("Meal Type", options=list(config.MEALS), index=1, key="planner_meal")
    with c3:
        menu_options = [str(m["name"]) for m in config.MENUS_BY_MEAL[meal_type]]
        menu_type = st.selectbox("Menu", options=menu_options, key="planner_menu")
    with c4:
        num_people = st.number_input(
            "Number of People",
            min_value=1,
            max_value=50,
            value=8,
            step=1,
            key="planner_people",
        )

    b1, b2 = st.columns([1, 1])
    with b1:
        gen_clicked = st.button("Generate Recommendation", type="primary", use_container_width=True)
    with b2:
        start_clicked = st.button("Start Meal", use_container_width=True)

    if gen_clicked or "current_recommendation" not in st.session_state:
        feedback_cpp = get_feedback_cons_per_person(meal_type=meal_type, menu_type=menu_type)
        st.session_state.current_recommendation = recommend_preparation(
            selected_date=selected_date.isoformat(),
            meal_type=meal_type,
            menu_type=menu_type,
            number_of_people=int(num_people),
            history_df=history_df,
            cons_model=cons_model,
            waste_model=waste_model,
            registry=registry,
            feedback_cons_per_person_override=feedback_cpp,
        )

    rec = st.session_state.current_recommendation
    if rec.get("is_ood_attendance"):
        st.warning(rec.get("ood_warning"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Recommended Preparation",
        f"{rec['recommended_food_kg']:.3f} kg",
        delta=f"{rec['recommended_per_person_kg']:.3f} kg / person",
    )
    m2.metric("Expected Consumption", f"{rec['predicted_consumption_kg']:.3f} kg")
    m3.metric(
        "Expected Waste (Bounded ≤ 2.5 kg)",
        f"{rec['expected_waste_kg']:.3f} kg",
        delta=f"{rec['expected_waste_pct']:.1f}% of prep",
    )
    m4.metric("Active Model Version", rec["model_version"])

    if start_clicked:
        session_id = f"REAL-{selected_date.strftime('%Y%m%d')}-{meal_type[:3].upper()}-{datetime.now().strftime('%H%M%S')}"
        database.create_or_start_session(
            session_id=session_id,
            selected_date=selected_date.isoformat(),
            meal_type=meal_type,
            menu_type=menu_type,
            expected_attendance=int(num_people),
            recommended_prepared_kg=float(rec["recommended_food_kg"]),
            original_predicted_waste_kg=float(rec["expected_waste_kg"]),
            model_version=str(rec["model_version"]),
            actual_prepared_kg=float(rec["recommended_food_kg"]),
            actual_attendance=int(num_people),
            session_status="started",
            db_path=config.DB_PATH,
        )
        st.session_state.active_session_id = session_id
        st.success(f"Meal session **{session_id}** started. Proceed to **B. Live Waste Monitor**.")


# ============================================================================
# SECTION B: LIVE WASTE MONITOR
# ============================================================================
def _plot_live_graph(history: list[dict]) -> plt.Figure:
    hist_df = pd.DataFrame(history)
    hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
    fig, ax = plt.subplots(figsize=(8.5, 2.8), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(hist_df["timestamp"], hist_df["weight_g"], color="#059669", linewidth=2.0)
    ax.fill_between(hist_df["timestamp"], hist_df["weight_g"], color="#10B981", alpha=0.12)
    ax.set_title("Live Measured Waste (USB Serial · Hardware Data)", fontsize=10, fontweight="bold", color="#0F172A", loc="left")
    ax.set_ylabel("Weight (g)", fontsize=9, color="#334155")
    ax.grid(axis="y", linestyle="--", color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


@st.fragment(run_every=1.0)
def _render_live_telemetry_panel(manager: SerialMonitorManager) -> None:
    snap = manager.get_snapshot()
    valid_live = (
        snap["connected"]
        and snap["sensor_status"] == "ok"
        and not snap["is_stale"]
        and snap["latest_weight_g"] is not None
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Measured Waste (g)", f"{snap['latest_weight_g']:.1f} g" if valid_live else "--")
    k2.metric("Measured Waste (kg)", f"{snap['latest_weight_kg']:.3f} kg" if valid_live else "--")

    if not snap["connected"]:
        hw_status = "Disconnected"
    elif snap["is_stale"] or snap["sensor_status"] == "stale":
        hw_status = "Stale (>5 s)"
    elif snap["sensor_status"] == "ok":
        hw_status = "Connected (Live)"
    else:
        hw_status = snap["sensor_status"].replace("_", " ").title()
    k3.metric("Hardware Status", hw_status)

    if valid_live and snap["is_weight_stable"]:
        stab_txt = f"Stable (Δ {snap['weight_spread_g']:.1f} g)"
    elif valid_live:
        stab_txt = f"Stabilizing (Δ {snap['weight_spread_g']} g)"
    else:
        stab_txt = "--"
    k4.metric("Stable Indicator", stab_txt)

    if snap.get("outside_prediction_range"):
        st.warning(
            f"Measured weight ({snap['latest_weight_kg']:.3f} kg) exceeds 2.5 kg ML prediction range; "
            "the genuine measurement is preserved without truncation."
        )

    if snap["history"]:
        fig = _plot_live_graph(snap["history"])
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.info("Connect the NodeMCU ESP8266 via USB Serial (115200 baud) to stream live readings.")


def render_live_waste_monitor(manager: SerialMonitorManager) -> None:
    st.markdown(
        '<span class="tag-badge tag-real">Live Hardware Data · NodeMCU ESP8266 + HX711 (USB Serial)</span>',
        unsafe_allow_html=True,
    )
    st.subheader("Section B: Live Waste Monitor")

    snap = manager.get_snapshot()
    ports = list_serial_ports()
    port_options = [p["device"] for p in ports]

    p1, p2, p3, p4 = st.columns([2.5, 1, 1, 1])
    with p1:
        selected_port = st.selectbox(
            "COM Port",
            options=port_options if port_options else ["No COM ports"],
            disabled=snap["connected"] or not port_options,
            key="live_com_port",
        )
    with p2:
        st.write("")
        st.write("")
        if st.button("Refresh Ports", use_container_width=True):
            st.rerun()
    with p3:
        st.write("")
        st.write("")
        if not snap["connected"]:
            if st.button("Connect", type="primary", use_container_width=True, disabled=not port_options):
                try:
                    manager.connect(selected_port, baudrate=DEFAULT_BAUDRATE)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Connect failed: {exc}")
        else:
            if st.button("Disconnect", use_container_width=True):
                manager.disconnect()
                st.rerun()
    with p4:
        st.write("")
        st.write("")
        if st.button("Tare ('t')", use_container_width=True, disabled=not snap["connected"]):
            manager.send_command("t")

    _render_live_telemetry_panel(manager)

    st.divider()
    st.markdown("**Finalize Active Meal Session**")

    active_id = st.session_state.get("active_session_id")
    active_session = database.get_session(active_id) if active_id else None

    if active_session is None or active_session["session_status"] == "finalized":
        st.caption("No active started session. Start a meal in **Section A: Meal Planner** first.")
        return

    st.caption(
        f"Active Session: `{active_id}` | {active_session['selected_date']} "
        f"{active_session['meal_type']} ({active_session['menu_type']})"
    )

    f1, f2 = st.columns(2)
    with f1:
        actual_prepared = st.number_input(
            "Actual Prepared Quantity (kg)",
            min_value=0.05,
            max_value=50.0,
            value=float(active_session["actual_prepared_kg"] or active_session["recommended_prepared_kg"]),
            step=0.1,
            key="finalize_prepared",
        )
    with f2:
        actual_attendance = st.number_input(
            "Actual Attendance",
            min_value=1,
            max_value=50,
            value=int(active_session["actual_attendance"] or active_session["expected_attendance"]),
            step=1,
            key="finalize_attendance",
        )

    confirm = st.checkbox(
        "Confirm all unconsumed food is in the bin and finalize this session.",
        key="finalize_confirm",
    )

    if st.button("Finalize Meal", type="primary", disabled=not confirm):
        latest_snap = manager.get_snapshot()
        ok, err = validate_finalization(
            snapshot=latest_snap,
            actual_prepared_kg=float(actual_prepared),
            actual_attendance=int(actual_attendance),
            session_id=active_id,
        )
        if not ok:
            st.error(err)
        else:
            result = finalize_meal_session(
                session_id=active_id,
                snapshot=latest_snap,
                actual_prepared_kg=float(actual_prepared),
                actual_attendance=int(actual_attendance),
            )
            st.session_state.last_feedback_result = result
            st.success(f"Session **{active_id}** finalized and saved to SQLite.")
            if result.get("retrain_due"):
                st.info("10 new real sessions reached! You can run candidate retraining in Section C.")


# ============================================================================
# SECTION C: FEEDBACK AND LEARNING
# ============================================================================
def render_feedback_and_learning() -> None:
    st.subheader("Section C: Feedback and Learning")

    _, _, registry = load_trained_models(config.MODELS_DIR)
    finalized_df = database.get_finalized_sessions(config.DB_PATH)
    real_count = len(finalized_df)

    last_fb = st.session_state.get("last_feedback_result")
    if last_fb is not None:
        fs = last_fb["finalized_session"]
        ur = last_fb["updated_recommendation"]
        st.markdown("**Latest Finalized Session Feedback**")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Predicted Waste (Revised)", f"{fs['revised_predicted_waste_kg']:.3f} kg")
        c2.metric("Actual Waste", f"{fs['actual_waste_kg']:.3f} kg")
        c3.metric("Absolute Error", f"{fs['prediction_error_kg']:.3f} kg")
        c4.metric("Actual Consumption", f"{fs['actual_consumed_kg']:.3f} kg")
        c5.metric("Actual Waste %", f"{fs['waste_percentage']:.1f}%")
        st.info(
            f"Updated recommendation for comparable future {ur['meal_type']} ({ur['menu_type']}, "
            f"{ur['number_of_people']} people): **{ur['recommended_food_kg']:.3f} kg**."
        )
    elif not finalized_df.empty:
        latest = finalized_df.iloc[-1]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Predicted Waste (Revised)", f"{latest['revised_predicted_waste_kg']:.3f} kg")
        c2.metric("Actual Waste", f"{latest['actual_waste_kg']:.3f} kg")
        c3.metric("Absolute Error", f"{latest['prediction_error_kg']:.3f} kg")
        c4.metric("Actual Consumption", f"{latest['actual_consumed_kg']:.3f} kg")
        c5.metric("Actual Waste %", f"{latest['waste_percentage']:.1f}%")
    else:
        st.info("Finalize at least one real meal session in Section B to see closed-loop feedback metrics.")

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Real Training Samples", str(real_count))
    m2.metric("Active Model Version", str(registry["model_version"]))
    m3.metric("Last Training Timestamp", str(registry["training_timestamp"])[:19].replace("T", " "))

    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("Retrain Model", type="primary", use_container_width=True):
            retrain_res = retrain_candidate_models()
            if retrain_res["promoted"]:
                st.success(retrain_res["message"])
            else:
                st.warning(retrain_res["message"])
    with b2:
        backups_dir = config.MODELS_DIR / "backups"
        backup_versions = sorted([p.name for p in backups_dir.iterdir() if p.is_dir()]) if backups_dir.exists() else []
        if backup_versions:
            target_v = st.selectbox("Rollback Target Version", options=backup_versions)
            if st.button("Rollback Model", use_container_width=True):
                rollback_model(target_v)
                st.success(f"Rolled back active model to {target_v}.")
        else:
            st.caption("Model rollback becomes available once a candidate model has been promoted.")


# ============================================================================
# SECTION D: HISTORY AND ANALYTICS
# ============================================================================
def render_history_and_analytics() -> None:
    st.subheader("Section D: History and Analytics")

    finalized_df = database.get_finalized_sessions(config.DB_PATH)
    model_hist_df = database.get_model_history(config.DB_PATH)

    if finalized_df.empty:
        st.info("No finalized real meal sessions recorded yet. Real history charts will populate once sessions are finalized.")
    else:
        st.markdown("**Completed Real Meal Sessions (`data_source = real_hardware`)**")
        st.dataframe(finalized_df, use_container_width=True, hide_index=True)

        csv_bytes = database.export_finalized_sessions_csv(config.DB_PATH)
        st.download_button(
            label="Export Finalized Meal Records (CSV)",
            data=csv_bytes,
            file_name="finalized_meal_sessions.csv",
            mime="text/csv",
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            fig1, ax1 = plt.subplots(figsize=(5.5, 3.0), facecolor="#FFFFFF")
            ax1.plot(finalized_df["selected_date"], finalized_df["revised_predicted_waste_kg"], marker="o", label="Predicted", color="#94A3B8")
            ax1.plot(finalized_df["selected_date"], finalized_df["actual_waste_kg"], marker="o", label="Actual", color="#059669")
            ax1.set_title("Predicted vs. Actual Waste (kg)", fontsize=10, fontweight="bold")
            ax1.legend()
            ax1.grid(axis="y", linestyle="--", color="#E2E8F0")
            fig1.autofmt_xdate()
            fig1.tight_layout()
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)

        with ch2:
            finalized_df["day_of_week"] = pd.to_datetime(finalized_df["selected_date"]).dt.day_name()
            by_day = finalized_df.groupby("day_of_week")["actual_waste_kg"].mean()
            fig2, ax2 = plt.subplots(figsize=(5.5, 3.0), facecolor="#FFFFFF")
            ax2.bar(by_day.index, by_day.values, color="#059669")
            ax2.set_title("Mean Waste by Day of Week (kg)", fontsize=10, fontweight="bold")
            ax2.grid(axis="y", linestyle="--", color="#E2E8F0")
            fig2.autofmt_xdate()
            fig2.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

        ch3, ch4 = st.columns(2)
        with ch3:
            by_meal = finalized_df.groupby("meal_type")["actual_waste_kg"].mean()
            fig3, ax3 = plt.subplots(figsize=(5.5, 3.0), facecolor="#FFFFFF")
            ax3.bar(by_meal.index, by_meal.values, color="#10B981")
            ax3.set_title("Mean Waste by Meal Type (kg)", fontsize=10, fontweight="bold")
            ax3.grid(axis="y", linestyle="--", color="#E2E8F0")
            fig3.tight_layout()
            st.pyplot(fig3, use_container_width=True)
            plt.close(fig3)

        with ch4:
            cpp = finalized_df["actual_consumed_kg"] / finalized_df["actual_attendance"].clip(lower=1)
            fig4, ax4 = plt.subplots(figsize=(5.5, 3.0), facecolor="#FFFFFF")
            ax4.plot(finalized_df["selected_date"], cpp, marker="o", color="#0F172A")
            ax4.set_title("Consumption per Person Trend (kg)", fontsize=10, fontweight="bold")
            ax4.grid(axis="y", linestyle="--", color="#E2E8F0")
            fig4.autofmt_xdate()
            fig4.tight_layout()
            st.pyplot(fig4, use_container_width=True)
            plt.close(fig4)

    st.divider()
    st.markdown("**Model Performance History (`model_history`)**")
    if not model_hist_df.empty:
        st.dataframe(model_hist_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No model training runs logged yet.")


def main() -> None:
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _ensure_bootstrap_registry_in_db()

    manager = _get_serial_manager()
    snap = manager.get_snapshot()
    pill_cls, pill_text = _format_connection_pill(snap)

    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <h1 class="app-title">Smart Food Waste Monitor</h1>
                <p class="app-subtitle">Adaptive Closed-Loop Canteen Monitoring &amp; Preparation Recommendation</p>
            </div>
            <span class="status-pill {pill_cls}">{pill_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_a, tab_b, tab_c, tab_d = st.tabs(
        [
            "A. Meal Planner",
            "B. Live Waste Monitor",
            "C. Feedback & Learning",
            "D. History & Analytics",
        ]
    )

    with tab_a:
        render_meal_planner()
    with tab_b:
        render_live_waste_monitor(manager)
    with tab_c:
        render_feedback_and_learning()
    with tab_d:
        render_history_and_analytics()


if __name__ == "__main__":
    main()
