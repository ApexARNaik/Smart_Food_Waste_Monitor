"""Standalone Closed-Loop Presentation Dashboard.

Demonstrates the adaptive, closed-loop Smart Food Waste Monitor workflow using
committed bootstrap ML artifacts and clearly labelled illustrative demonstration
values. Completely independent of physical hardware or serial ports.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WASTE_METRICS_CSV = PROJECT_ROOT / "results" / "waste_model_metrics.csv"
NEXT_MEAL_JSON = PROJECT_ROOT / "results" / "next_meal_prediction.json"
REGISTRY_JSON = PROJECT_ROOT / "results" / "models" / "registry.json"

st.set_page_config(
    page_title="Smart Food Waste Monitor — Closed-Loop Presentation",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS = """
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
    width: 265px !important;
}
.block-container {
    padding-top: 0.9rem;
    padding-bottom: 0.7rem;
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
.pres-title { font-size: 1.5rem; font-weight: 700; color: #0F172A; margin: 0; }
.pres-subtitle { font-size: 0.86rem; color: #475569; margin: 0.15rem 0 0 0; }
.pill-demo {
    background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0;
    font-size: 0.78rem; font-weight: 600; padding: 0.25rem 0.75rem; border-radius: 999px;
}
.kpi-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 0.65rem 0.85rem; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}
.kpi-label {
    font-size: 0.72rem; font-weight: 600; color: #64748B;
    text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 0.2rem;
}
.kpi-val { font-size: 1.38rem; font-weight: 700; color: #0F172A; line-height: 1.15; }
.kpi-green { color: #059669; }
.kpi-sub { font-size: 0.73rem; color: #475569; margin-top: 0.18rem; }
.section-bar {
    display: flex; justify-content: space-between; align-items: center;
    margin: 0.35rem 0 0.4rem 0;
}
.section-heading {
    font-size: 0.9rem; font-weight: 700; color: #0F172A;
    text-transform: uppercase; letter-spacing: 0.04em; margin: 0;
}
.badge {
    background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1;
    font-size: 0.7rem; font-weight: 600; padding: 0.14rem 0.52rem;
    border-radius: 6px; text-transform: uppercase;
}
.badge-green {
    background: #ECFDF5; color: #047857; border-color: #A7F3D0;
}
.spec-card {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.75rem 0.85rem;
}
.spec-row {
    display: flex; justify-content: space-between; padding: 0.35rem 0;
    border-bottom: 1px solid #E2E8F0; font-size: 0.8rem;
}
.spec-row:last-child { border-bottom: none; }
</style>
"""


def _load_artifacts() -> tuple[pd.DataFrame, dict, dict]:
    waste_df = pd.read_csv(WASTE_METRICS_CSV)
    with open(NEXT_MEAL_JSON, encoding="utf-8") as f:
        rec = json.load(f)
    with open(REGISTRY_JSON, encoding="utf-8") as f:
        reg = json.load(f)
    return waste_df, rec, reg


def main() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    waste_df, rec, reg = _load_artifacts()

    planned_kg = float(rec["recommended_food_kg"])
    pred_waste_kg = float(rec["expected_waste_kg"])
    pred_cons_kg = float(rec["predicted_consumption_kg"])
    # Illustrative closed-loop demonstration measurement (not real hardware)
    example_actual_waste_kg = 0.380
    example_actual_cons_kg = round(planned_kg - example_actual_waste_kg, 3)
    example_error_kg = round(abs(pred_waste_kg - example_actual_waste_kg), 3)
    # Smoothed immediate feedback correction (alpha=0.25)
    model_cpp = pred_cons_kg / max(1, int(rec["number_of_people"]))
    actual_cpp = example_actual_cons_kg / max(1, int(rec["number_of_people"]))
    blended_cpp = 0.75 * model_cpp + 0.25 * actual_cpp
    updated_rec_kg = round(blended_cpp * int(rec["number_of_people"]) * 1.05, 3)

    with st.sidebar:
        st.markdown(
            f"""
            <div class="spec-card">
                <div style="font-weight:700;font-size:0.84rem;margin-bottom:0.45rem;">CLOSED-LOOP WORKFLOW</div>
                <div class="spec-row"><span>1. Plan Meal</span><span><b>{rec['meal_type'].title()}</b></span></div>
                <div class="spec-row"><span>Date</span><span><b>{rec['selected_date']}</b></span></div>
                <div class="spec-row"><span>Menu</span><span><b>{rec['menu_type']}</b></span></div>
                <div class="spec-row"><span>Attendance</span><span><b>{rec['number_of_people']} people</b></span></div>
                <div class="spec-row"><span>2. Recommend</span><span><b>{planned_kg:.3f} kg</b></span></div>
                <div class="spec-row"><span>3. Measure (USB)</span><span><b>{int(example_actual_waste_kg * 1000)} g</b></span></div>
                <div class="spec-row"><span>4. Feedback</span><span><b>{updated_rec_kg:.3f} kg</b></span></div>
                <div class="spec-row"><span>Model Version</span><span><b>{reg['model_version']}</b></span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="pres-header">
            <div>
                <h1 class="pres-title">Smart Food Waste Monitor</h1>
                <p class="pres-subtitle">Adaptive Closed-Loop Food Preparation Recommendation System</p>
            </div>
            <span class="pill-demo">Demonstration Preview · Synthetic &amp; Illustrative Data</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-bar">
            <h2 class="section-heading">Pre-Meal Recommendation &amp; Closed-Loop Feedback</h2>
            <span class="badge badge-green">Max Waste Bound ≤ 2.5 kg · 5% Safety Buffer</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">Recommended Prep</div>
            <div class="kpi-val kpi-green">{planned_kg:.3f} kg</div>
            <div class="kpi-sub">{rec['recommended_per_person_kg']:.3f} kg/person</div></div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">Predicted Waste</div>
            <div class="kpi-val">{pred_waste_kg:.3f} kg</div>
            <div class="kpi-sub">Bounded ≤ 2.5 kg ({rec['expected_waste_pct']:.1f}%)</div></div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">Example Actual Waste</div>
            <div class="kpi-val">{example_actual_waste_kg:.3f} kg</div>
            <div class="kpi-sub">380.0 g (Illustrative USB Reading)</div></div>""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">Feedback Error</div>
            <div class="kpi-val">{example_error_kg:.3f} kg</div>
            <div class="kpi-sub">Actual cons: {example_actual_cons_kg:.3f} kg</div></div>""",
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">Updated Next Prep</div>
            <div class="kpi-val kpi-green">{updated_rec_kg:.3f} kg</div>
            <div class="kpi-sub">Smoothed feedback (α = 0.25)</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(6.2, 2.9), facecolor="#FFFFFF")
        best_idx = int(waste_df["val_mae_kg"].idxmin())
        colors = ["#059669" if i == best_idx else "#94A3B8" for i in waste_df.index]
        short = [m.replace(" baseline", "").replace(" Regressor", "").replace("Regression", "Reg.") for m in waste_df["model"]]
        bars = ax1.bar(short, waste_df["test_mae_kg"], color=colors, width=0.52)
        ax1.set_title("Model B: Waste Prediction Test MAE (Simulated Data)", fontsize=10, fontweight="bold", loc="left")
        ax1.set_ylabel("MAE (kg)", fontsize=9)
        ax1.set_ylim(0, max(waste_df["test_mae_kg"]) * 1.24)
        ax1.grid(axis="y", linestyle="--", color="#E2E8F0")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.tick_params(axis="x", rotation=18, labelsize=8)
        for b, v in zip(bars, waste_df["test_mae_kg"]):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        fig1.tight_layout()
        st.pyplot(fig1, use_container_width=True)
        plt.close(fig1)

    with c2:
        # Illustrative closed-loop learning progression
        stages = ["v1.0-bootstrap\n(0 real)", "v1.1-cand\n(10 real, illus.)", "v1.2-cand\n(20 real, illus.)"]
        maes = [float(reg["waste_model"]["val_mae_kg"]), 0.152, 0.138]
        fig2, ax2 = plt.subplots(figsize=(6.2, 2.9), facecolor="#FFFFFF")
        ax2.plot(stages, maes, marker="o", color="#059669", linewidth=2.2, markersize=6)
        ax2.fill_between(stages, maes, color="#10B981", alpha=0.12)
        ax2.set_title("Model Learning History (Bootstrap + Illustrative Progression)", fontsize=10, fontweight="bold", loc="left")
        ax2.set_ylabel("Validation Waste MAE (kg)", fontsize=9)
        ax2.set_ylim(0, max(maes) * 1.28)
        ax2.grid(axis="y", linestyle="--", color="#E2E8F0")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.tick_params(labelsize=8.3)
        for x, y in zip(stages, maes):
            ax2.text(x, y + 0.008, f"{y:.3f} kg", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)


if __name__ == "__main__":
    main()
