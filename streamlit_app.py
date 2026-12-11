"""Interactive demo: Bayesian hydrogen refuelling demand (synthetic data).

Run locally:  streamlit run streamlit_app.py
The app loads precomputed posterior draws from outputs/posterior_draws.csv,
so it starts instantly and never reruns MCMC. Every interaction is a fast
posterior predictive simulation from those 2,000 draws.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
NAVY, TEAL, RED, GREY = "#14365e", "#1b8a7a", "#c0392b", "#6b7a8d"
STATIONS = ["Station A", "Station B", "Station C", "Station D", "Station E", "Station F"]
BASE_TRUCK_FLOW = np.array([900, 1400, 2100, 1800, 1200, 750], dtype=float)
MEAN_KG_PER_FILL, KG_LOG_SIGMA = 28.0, 0.25
PRESETS = {"Low adoption": 0.5, "Central adoption": 1.0, "High adoption": 1.8}

st.set_page_config(page_title="Bayesian Hydrogen Demand", page_icon="H2", layout="wide")


@st.cache_data
def load_draws() -> np.ndarray:
    return pd.read_csv(ROOT / "outputs" / "posterior_draws.csv").to_numpy()


@st.cache_data
def load_summary() -> pd.DataFrame:
    return pd.read_csv(ROOT / "outputs" / "posterior_summary.csv")


def flow_zscores(flow_multiplier: float) -> np.ndarray:
    """Standardised log truck flow, shifted by a corridor-wide flow change."""
    log_flow = np.log(BASE_TRUCK_FLOW)
    sd = log_flow.std(ddof=0)
    return (log_flow - log_flow.mean()) / sd + np.log(flow_multiplier) / sd


def simulate(draws, multiplier, capacity, flow_multiplier, weekend, month):
    """Posterior predictive kg/day for every station. Returns dict of arrays."""
    rng = np.random.default_rng(7)  # fixed seed: stable comparisons between settings
    z = flow_zscores(flow_multiplier)
    mu = np.log(MEAN_KG_PER_FILL) - KG_LOG_SIGMA**2 / 2
    results = {}
    for s, station in enumerate(STATIONS):
        x = np.array([1.0, z[s], float(weekend), month - 3.0])
        lam = np.exp(draws @ x) * multiplier
        events = rng.poisson(lam)
        kg = events * rng.lognormal(mu, KG_LOG_SIGMA, size=len(draws))
        results[station] = {
            "kg": kg,
            "mean": float(kg.mean()),
            "p2_5": float(np.percentile(kg, 2.5)),
            "p50": float(np.percentile(kg, 50)),
            "p97_5": float(np.percentile(kg, 97.5)),
            "p5": float(np.percentile(kg, 5)),
            "p95": float(np.percentile(kg, 95)),
            "prob_exceeds": float(np.mean(kg > capacity)),
            "mean_events": float(events.mean()),
        }
    return results


def main() -> None:
    draws = load_draws()
    summary = load_summary()

    st.title("Bayesian Hydrogen Refuelling Demand")
    st.markdown(
        "How much hydrogen will corridor refuelling stations need, and how likely "
        "is demand to exceed the capacity we build? This demo explores a Bayesian "
        "Poisson regression fitted by a Metropolis-Hastings sampler written from "
        "scratch, using **synthetic data** generated from stated assumptions. "
        "Move the controls and watch the uncertainty, not just the average."
    )

    with st.sidebar:
        st.header("Scenario controls")
        preset = st.radio("Adoption scenario", list(PRESETS) + ["Custom"], index=1)
        default_mult = PRESETS.get(preset, 1.0)
        multiplier = st.slider(
            "Adoption multiplier", 0.2, 2.5, float(default_mult), 0.05,
            help="Scales the refuelling event rate. Presets: low 0.5, central 1.0, high 1.8.",
            key=f"mult_{preset}",
        )
        station = st.selectbox("Station", STATIONS, index=2)
        capacity = st.slider("Station capacity (kg/day)", 200, 2000, 500, 25)
        flow_pct = st.slider("Truck flow adjustment (%)", -50, 100, 0, 5,
                             help="Corridor-wide change in truck flow, applied through the model.")
        month = st.slider("Month", 0, 12, 6, 1, help="Adoption trend continues at the fitted rate.")
        weekend = st.toggle("Weekend", value=False)
        st.caption("Synthetic data only. No real corridor is represented.")

    results = simulate(draws, multiplier, capacity, 1 + flow_pct / 100, weekend, month)
    sel = results[station]
    corridor_total = sum(r["mean"] for r in results.values())

    st.subheader(f"{station} at {multiplier:.2f}x adoption, month {month}"
                 f"{', weekend' if weekend else ', weekday'}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Posterior mean demand", f"{sel['mean']:,.0f} kg/day",
              f"{sel['mean_events']:.1f} refuelling events/day", delta_color="off")
    c2.metric("95% predictive interval (kg/day)", f"{sel['p2_5']:,.0f} to {sel['p97_5']:,.0f}",
              f"median {sel['p50']:,.0f} kg/day", delta_color="off")
    c3.metric("P(demand exceeds capacity)", f"{sel['prob_exceeds']:.1%}",
              f"capacity {capacity:,} kg/day", delta_color="off")
    c4.metric("Corridor total (6 stations)", f"{corridor_total:,.0f} kg/day",
              "sum of station means", delta_color="off")

    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Histogram(x=sel["kg"], nbinsx=45, marker_color=TEAL, opacity=0.85))
        fig.add_vline(x=capacity, line_color=RED, line_dash="dash",
                      annotation_text=f"Capacity {capacity:,} kg/day", annotation_position="top left")
        fig.add_vline(x=sel["mean"], line_color=NAVY, annotation_text="Mean", annotation_position="top right")
        fig.update_layout(title=f"Posterior predictive demand: {station}",
                          xaxis_title="Hydrogen demand (kg/day)", yaxis_title="Draws",
                          template="plotly_white", height=380, margin=dict(t=50, b=40))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Bar(
            x=STATIONS, y=[results[s]["p50"] for s in STATIONS], marker_color=NAVY,
            error_y=dict(type="data", symmetric=False,
                         array=[results[s]["p95"] - results[s]["p50"] for s in STATIONS],
                         arrayminus=[results[s]["p50"] - results[s]["p5"] for s in STATIONS]),
            name="Median, 5th to 95th percentile"))
        fig.add_hline(y=capacity, line_color=RED, line_dash="dash",
                      annotation_text=f"Capacity {capacity:,} kg/day")
        fig.update_layout(title="Demand by station (median and 90% interval)",
                          yaxis_title="Hydrogen demand (kg/day)",
                          template="plotly_white", height=380, margin=dict(t=50, b=40),
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        probs = [results[s]["prob_exceeds"] for s in STATIONS]
        fig = go.Figure(go.Bar(x=STATIONS, y=probs,
                               marker_color=[RED if p > 0.5 else TEAL for p in probs],
                               text=[f"{p:.0%}" for p in probs], textposition="outside"))
        fig.update_layout(title="Probability demand exceeds capacity, by station",
                          yaxis_title="Probability", yaxis_range=[0, 1.08],
                          template="plotly_white", height=360, margin=dict(t=50, b=40))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        param = st.selectbox("Posterior parameter", summary["parameter"].tolist(), index=1)
        j = summary.index[summary["parameter"] == param][0]
        fig = go.Figure(go.Histogram(x=draws[:, j], nbinsx=45, marker_color=GREY, opacity=0.9))
        fig.add_vline(x=float(summary.loc[j, "posterior_mean"]), line_color=NAVY,
                      annotation_text="Posterior mean")
        fig.update_layout(title=f"Posterior distribution: {param} (2,000 saved draws)",
                          xaxis_title="Parameter value (log scale)", yaxis_title="Draws",
                          template="plotly_white", height=360, margin=dict(t=50, b=40))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Results table")
    table = pd.DataFrame([
        {"Station": s, "Mean kg/day": round(r["mean"]),
         "Median kg/day": round(r["p50"]),
         "95% interval": f"{r['p2_5']:,.0f} to {r['p97_5']:,.0f}",
         "P(exceeds capacity)": f"{r['prob_exceeds']:.1%}"}
        for s, r in results.items()])
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.subheader("What this means")
    busiest = max(results, key=lambda s: results[s]["prob_exceeds"])
    st.markdown(
        f"At the current settings, **{station}** has a {sel['prob_exceeds']:.0%} chance of "
        f"exceeding {capacity:,} kg/day, and **{busiest}** is the most capacity-constrained "
        f"station on the corridor. Capacity money belongs at the busy end first; quiet "
        f"stations can wait until adoption is clearer. Try the high adoption preset and "
        f"watch the exceedance probabilities, then raise capacity until the risk is acceptable."
    )

    st.divider()
    st.caption(
        "Assumptions and limitations: all data are synthetic, generated from stated "
        "assumptions (truck flows 750 to 2,100 per day, mean fill 28 kg, Poisson events). "
        "No real corridor, station or sales data are represented, and kg values are not a "
        "forecast for any real place. The model assumes Poisson variance and independent "
        "stations; adoption scenarios are simple multipliers, not a fleet turnover model. "
        "Posterior draws are precomputed by main.py (4 chains, R-hat at most 1.001); "
        "this app only simulates forward from them. By Samiur Rahman, Doctoral Researcher, "
        "University of Gloucestershire."
    )


if __name__ == "__main__":
    main()
