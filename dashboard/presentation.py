"""Standalone Static Presentation Dashboard for the Smart Food Waste Monitor.

Displays a fully populated demonstration state combining:
  - Fixed synthetic hardware telemetry & 60-second weight history (illustrative only)
  - Actual committed ML evaluation metrics & next-meal prediction from results/

Designed to fit within a single 1920x1080 or 2560x1440 desktop viewport with
zero hardware/serial dependencies, no auto-refresh, and no empty states.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_CSV_PATH = PROJECT_ROOT / "results" / "model_metrics.csv"
NEXT_MEAL_JSON_PATH = PROJECT_ROOT / "results" / "next_meal_prediction.json"

st.set_page_config(
    page_title="Smart Food Waste Monitor — Presentation",
    layout="wide",
    initial_sidebar_state="expanded",
)

_PRESENTATION_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {display: none;}
[data-testid="stToolbar"] {display: none;}
[data-testid="stDecoration"] {display: none;}

html, body, [data-testid="stAppViewContainer"] {
    background-color: #F8FAFC;
    color: #1E293B;
}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
    width: 260px !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.1rem;
    padding-left: 1rem;
    padding-right: 1rem;
}

.block-container {
    padding-top: 0.9rem;
    padding-bottom: 0.6rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
    max-width: 1620px;
}

.pres-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #059669;
    border-radius: 10px;
    padding: 0.7rem 1.2rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
.pres-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.15;
}
.pres-subtitle {
    font-size: 0.88rem;
    color: #475569;
    margin: 0.15rem 0 0 0;
}
.header-right {
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.pill-demo {
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
}
.pill-sdg {
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #CBD5E1;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
}

.section-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 0.35rem 0 0.45rem 0;
}
.section-heading {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0F172A;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0;
}
.data-badge-hw {
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 6px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.data-badge-ml {
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #CBD5E1;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 6px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    height: 100%;
}
.kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 0.2rem;
    white-space: normal;
}
.kpi-val {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
    white-space: normal;
}
.kpi-val-green {
    color: #059669;
}
.kpi-sub {
    font-size: 0.74rem;
    color: #475569;
    margin-top: 0.18rem;
}
.status-chip {
    display: inline-block;
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    margin-top: 0.12rem;
}

.sidebar-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.75rem 0.85rem;
    margin-top: 0.4rem;
}
.sidebar-title {
    font-size: 0.86rem;
    font-weight: 700;
    color: #0F172A;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0 0 0.55rem 0;
}
.spec-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.38rem 0;
    border-bottom: 1px solid #E2E8F0;
    font-size: 0.82rem;
}
.spec-row:last-child {
    border-bottom: none;
}
.spec-key {
    color: #64748B;
    font-weight: 500;
}
.spec-val {
    color: #0F172A;
    font-weight: 600;
    text-align: right;
}
</style>
"""


def _build_synthetic_60s_series() -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic 60-second synthetic weight curve (0 -> 850.0 g)."""
    rng = np.random.default_rng(123)
    seconds = np.arange(0, 61, 1)
    weights = np.zeros_like(seconds, dtype=float)

    # Gradual additions across 10-second intervals with minor +/- 3 g sensor fluctuation
    for i, t in enumerate(seconds):
        if t < 10:
            base = 0.0
        elif t < 20:
            base = 250.0 * ((t - 9) / 10.0) if t < 13 else 250.0
        elif t < 30:
            base = 250.0 + (170.0 * ((t - 19) / 4.0) if t < 23 else 170.0)
        elif t < 40:
            base = 420.0 + (180.0 * ((t - 29) / 4.0) if t < 33 else 180.0)
        elif t < 50:
            base = 600.0 + (150.0 * ((t - 39) / 4.0) if t < 43 else 150.0)
        else:
            base = 750.0 + (100.0 * ((t - 49) / 4.0) if t < 53 else 100.0)

        noise = float(rng.normal(0.0, 2.2)) if t > 0 else 0.0
        weights[i] = max(0.0, round(base + noise, 1))

    weights[0] = 0.0
    weights[-1] = 850.0
    return seconds, weights


def _load_committed_results() -> tuple[pd.DataFrame, dict]:
    """Load actual ML metrics and next-meal prediction from results/."""
    metrics_df = pd.read_csv(METRICS_CSV_PATH)
    with open(NEXT_MEAL_JSON_PATH, encoding="utf-8") as f:
        next_meal = json.load(f)
    return metrics_df, next_meal


def _plot_weight_history_chart() -> plt.Figure:
    """Plot the 60-second synthetic weight accumulation chart."""
    seconds, weights = _build_synthetic_60s_series()
    fig, ax = plt.subplots(figsize=(5.6, 2.7), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(seconds, weights, color="#059669", linewidth=2.2)
    ax.fill_between(seconds, weights, color="#10B981", alpha=0.14)
    ax.scatter([seconds[-1]], [weights[-1]], color="#065F46", s=42, zorder=5)
    ax.annotate(
        "850.0 g",
        xy=(seconds[-1], weights[-1]),
        xytext=(-44, 8),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#A7F3D0", lw=0.8),
    )
    ax.set_title("Weight History (60 s · Synthetic Sensor Data)", fontsize=10, fontweight="bold", color="#0F172A", loc="left")
    ax.set_xlabel("Elapsed Time (seconds)", fontsize=8.8, color="#475569")
    ax.set_ylabel("Weight (g)", fontsize=8.8, color="#475569")
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 1000)
    ax.grid(axis="y", linestyle="--", color="#E2E8F0", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=8.3)
    fig.tight_layout()
    return fig


def _plot_model_comparison_chart(metrics_df: pd.DataFrame) -> plt.Figure:
    """Plot actual ML model MAE comparison from results/model_metrics.csv."""
    fig, ax = plt.subplots(figsize=(5.4, 2.7), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    best_idx = int(metrics_df["mae_kg"].idxmin())
    colors = ["#059669" if idx == best_idx else "#94A3B8" for idx in metrics_df.index]
    short_names = [
        m.replace("Historical average", "Historical\nAvg")
        .replace("Last-week average", "Last-Week\nAvg")
        .replace("Linear Regression", "Linear\nRegression")
        .replace("Random Forest", "Random\nForest")
        for m in metrics_df["model"]
    ]

    bars = ax.bar(short_names, metrics_df["mae_kg"], color=colors, width=0.52)
    ax.set_title("Model MAE Comparison (Simulated Data)", fontsize=10, fontweight="bold", color="#0F172A", loc="left")
    ax.set_ylabel("Test MAE (kg)", fontsize=8.8, color="#475569")
    ax.set_ylim(0, max(metrics_df["mae_kg"]) * 1.24)
    ax.grid(axis="y", linestyle="--", color="#E2E8F0", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=8.3)

    for bar, val in zip(bars, metrics_df["mae_kg"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(metrics_df["mae_kg"]) * 0.025,
            f"{val:.2f} kg",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    fig.tight_layout()
    return fig


def _plot_planned_vs_recommended_chart(
    planned_kg: float,
    pred_waste_kg: float,
    rec_prep_kg: float,
    reduction_kg: float,
) -> plt.Figure:
    """Plot Planned vs. Recommended food preparation comparison."""
    fig, ax = plt.subplots(figsize=(5.4, 2.7), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    labels = ["Planned\nPreparation", "Recommended\n(+5% Margin)", "Predicted\nWaste", "Potential\nReduction"]
    values = [planned_kg, rec_prep_kg, pred_waste_kg, reduction_kg]
    colors = ["#94A3B8", "#059669", "#F59E0B", "#10B981"]

    bars = ax.bar(labels, values, color=colors, width=0.52)
    ax.set_title("Preparation Plan vs. ML Recommendation", fontsize=10, fontweight="bold", color="#0F172A", loc="left")
    ax.set_ylabel("Quantity (kg)", fontsize=8.8, color="#475569")
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(axis="y", linestyle="--", color="#E2E8F0", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=8.3)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values) * 0.025,
            f"{val:.2f} kg",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    fig.tight_layout()
    return fig


def _render_sidebar() -> None:
    """Render compact static system overview sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-title">System Overview</div>
                <div class="spec-row"><span class="spec-key">Device</span><span class="spec-val">NodeMCU ESP8266</span></div>
                <div class="spec-row"><span class="spec-key">Sensor</span><span class="spec-val">Load Cell + HX711</span></div>
                <div class="spec-row"><span class="spec-key">Interface</span><span class="spec-val">USB Serial</span></div>
                <div class="spec-row"><span class="spec-key">Baud Rate</span><span class="spec-val">115200</span></div>
                <div class="spec-row"><span class="spec-key">Sampling</span><span class="spec-val">1 Hz (10-avg)</span></div>
                <div class="spec-row"><span class="spec-key">Calibration</span><span class="spec-val">Configured</span></div>
                <div class="spec-row"><span class="spec-key">Cal. Factor</span><span class="spec-val">883.6947 counts/g</span></div>
                <div class="spec-row"><span class="spec-key">Mode</span><span class="spec-val">Presentation</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.markdown(_PRESENTATION_CSS, unsafe_allow_html=True)
    _render_sidebar()

    metrics_df, next_meal = _load_committed_results()
    best_model_name = str(next_meal["best_model"])
    best_row = metrics_df[metrics_df["model"] == best_model_name].iloc[0]

    expected_students = int(next_meal["next_meal"]["students_expected"])
    planned_kg = float(next_meal["next_meal"]["planned_food_prepared_kg"])
    pred_waste_kg = float(next_meal["predicted_waste_kg"])
    rec_prep_kg = float(next_meal["recommended_preparation_kg"])
    reduction_kg = round(planned_kg - rec_prep_kg, 2)
    reduction_pct = (reduction_kg / planned_kg) * 100.0 if planned_kg > 0 else 0.0

    # Header
    st.markdown(
        """
        <div class="pres-header">
            <div>
                <h1 class="pres-title">Smart Food Waste Monitor</h1>
                <p class="pres-subtitle">Intelligent Canteen Waste Monitoring &amp; Prediction</p>
            </div>
            <div class="header-right">
                <span class="pill-sdg">SDG 12.3</span>
                <span class="pill-demo">Demonstration Mode</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Section 1: Hardware Monitoring (Synthetic Demonstration Data)
    st.markdown(
        """
        <div class="section-bar">
            <h2 class="section-heading">Hardware Bin Monitoring (NodeMCU ESP8266 · USB Serial)</h2>
            <span class="data-badge-hw">Synthetic Sensor Data</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    h1, h2, h3, h4 = st.columns(4)
    with h1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Current Food Waste</div>
                <div class="kpi-val kpi-val-green">850.0 g</div>
                <div class="kpi-sub">0.850 kg net weight</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Sensor Status</div>
                <div><span class="status-chip">Operational</span></div>
                <div class="kpi-sub">Sampling interval: 1 second</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h3:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Calibration Status</div>
                <div><span class="status-chip">Calibrated</span></div>
                <div class="kpi-sub">883.6947 counts/g</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h4:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Hardware Interface</div>
                <div class="kpi-val" style="font-size: 1.2rem;">USB Serial</div>
                <div class="kpi-sub">NodeMCU ESP8266 · 115200 baud</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    # Section 2: ML Prediction Summary (Simulated Canteen Data)
    st.markdown(
        """
        <div class="section-bar">
            <h2 class="section-heading">ML Waste Prediction &amp; Preparation Recommendation</h2>
            <span class="data-badge-ml">Simulated Canteen Data</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Best Model</div>
                <div class="kpi-val" style="font-size: 1.18rem;">{best_model_name}</div>
                <div class="kpi-sub">MAE {best_row['mae_kg']:.2f} kg · RMSE {best_row['rmse_kg']:.2f} kg</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Baseline Improvement</div>
                <div class="kpi-val kpi-val-green">+{best_row['mae_improvement_vs_baseline_pct']:.2f}%</div>
                <div class="kpi-sub">Expected: {expected_students} students</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Predicted Waste</div>
                <div class="kpi-val">{pred_waste_kg:.2f} kg</div>
                <div class="kpi-sub">Planned prep: {planned_kg:.2f} kg</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Recommended Prep</div>
                <div class="kpi-val kpi-val-green">{rec_prep_kg:.2f} kg</div>
                <div class="kpi-sub">Consumption + 5% margin</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m5:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Potential Reduction</div>
                <div class="kpi-val kpi-val-green">{reduction_pct:.2f}%</div>
                <div class="kpi-sub">{reduction_kg:.2f} kg saved next meal</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    # Row 3: Three Prominent Charts Side-by-Side
    c1, c2, c3 = st.columns(3)
    with c1:
        fig1 = _plot_weight_history_chart()
        st.pyplot(fig1, use_container_width=True)
        plt.close(fig1)
    with c2:
        fig2 = _plot_model_comparison_chart(metrics_df)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)
    with c3:
        fig3 = _plot_planned_vs_recommended_chart(
            planned_kg, pred_waste_kg, rec_prep_kg, reduction_kg
        )
        st.pyplot(fig3, use_container_width=True)
        plt.close(fig3)


if __name__ == "__main__":
    main()
