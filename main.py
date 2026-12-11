"""Entry point: simulate synthetic corridor data, fit the Bayesian model,
run diagnostics, and produce scenario planning output and charts.

Usage:  python3 main.py
All data are synthetic, generated from the assumptions in
bayesian_hydrogen/data.py. Nothing here is a measurement of a real corridor.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bayesian_hydrogen.data import (
    CAPACITY_KG_PER_DAY, KG_LOG_SIGMA, MEAN_KG_PER_FILL, PARAM_NAMES, SCENARIOS,
    STATIONS, TRUE_BETA, design_from_frame, generate_synthetic, make_design,
)
from bayesian_hydrogen.diagnostics import autocorrelation, summarise
from bayesian_hydrogen.model import run_chains

ROOT = Path(__file__).resolve().parent
SEED = 42
sns.set_theme(style="whitegrid")


def posterior_predictive(flat: np.ndarray, seed: int = SEED) -> pd.DataFrame:
    """Weekday demand in month 6 at each station, per adoption scenario.

    For each posterior draw: lambda is scaled by the scenario adoption
    multiplier, events are drawn from Poisson(lambda), and kg demand is
    events times a lognormal daily mean fill size (assumed mean 28 kg).
    This mixes parameter uncertainty with day-to-day randomness.
    """
    rng = np.random.default_rng(seed + 7)
    draws = flat[rng.choice(len(flat), size=2000, replace=False)]
    mu = np.log(MEAN_KG_PER_FILL) - KG_LOG_SIGMA**2 / 2
    rows = []
    for scenario, multiplier in SCENARIOS.items():
        for s, station in enumerate(STATIONS):
            x = make_design(np.array([s]), np.array([0.0]), np.array([6.0]))[0]
            lam = np.exp(draws @ x) * multiplier
            events = rng.poisson(lam)
            kg = events * rng.lognormal(mu, KG_LOG_SIGMA, size=len(draws))
            rows.append({
                "scenario": scenario,
                "adoption_multiplier": multiplier,
                "station": station,
                "mean_events_per_day": float(events.mean()),
                "mean_kg_per_day": float(kg.mean()),
                "kg_p5": float(np.percentile(kg, 5)),
                "kg_p50": float(np.percentile(kg, 50)),
                "kg_p95": float(np.percentile(kg, 95)),
                "prob_exceeds_capacity": float(np.mean(kg > CAPACITY_KG_PER_DAY)),
            })
    return pd.DataFrame(rows)


def chart_posteriors(chains: np.ndarray, summary: list[dict]) -> None:
    flat = chains.reshape(-1, chains.shape[2])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, ax in enumerate(axes.flat):
        sns.histplot(flat[:, j], bins=45, kde=True, ax=ax, color="#1b6ca8")
        ax.axvline(TRUE_BETA[j], color="#c0392b", linestyle="--", label="True value used in simulation")
        ax.axvline(summary[j]["posterior_mean"], color="black", label="Posterior mean")
        ax.set_title(f"Posterior: {PARAM_NAMES[j]}")
        ax.set_xlabel("Parameter value (log scale)")
        ax.legend(fontsize=8)
    fig.suptitle("Posterior distributions (synthetic data, 4 chains pooled)")
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "posterior_distributions.png", dpi=150)
    plt.close(fig)


def chart_traces(chains: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, ax in enumerate(axes.flat):
        for c in range(chains.shape[0]):
            ax.plot(chains[c, :, j], linewidth=0.4, alpha=0.7, label=f"Chain {c + 1}")
        ax.set_title(f"Trace plot: {PARAM_NAMES[j]}")
        ax.set_xlabel("Iteration after burn-in")
        ax.set_ylabel("Value")
        ax.legend(fontsize=8, ncol=4)
    fig.suptitle("MCMC trace plots (synthetic data)")
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "trace_plots.png", dpi=150)
    plt.close(fig)


def chart_autocorrelation(chains: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for j, name in enumerate(PARAM_NAMES):
        rho = np.mean([autocorrelation(chains[c, :, j], 60) for c in range(chains.shape[0])], axis=0)
        ax.plot(rho, label=name)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Autocorrelation by lag, averaged over chains (synthetic data)")
    ax.set_xlabel("Lag (iterations)")
    ax.set_ylabel("Autocorrelation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "autocorrelation.png", dpi=150)
    plt.close(fig)


def chart_scenarios(scen: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colours = {"Low adoption": "#7fb3d5", "Central adoption": "#1b6ca8", "High adoption": "#c0392b"}
    width = 0.25
    x = np.arange(len(STATIONS))
    for i, (scenario, colour) in enumerate(colours.items()):
        sub = scen[scen["scenario"] == scenario]
        offset = (i - 1) * width
        yerr = np.vstack([sub["kg_p50"] - sub["kg_p5"], sub["kg_p95"] - sub["kg_p50"]])
        ax.bar(x + offset, sub["kg_p50"], width=width, color=colour, label=scenario)
        ax.errorbar(x + offset, sub["kg_p50"], yerr=yerr, fmt="none", ecolor="black", capsize=3, linewidth=0.8)
    ax.axhline(CAPACITY_KG_PER_DAY, color="black", linestyle="--",
               label=f"Assumed station capacity ({CAPACITY_KG_PER_DAY:.0f} kg/day)")
    ax.set_xticks(x, STATIONS)
    ax.set_ylabel("Hydrogen demand (kg per weekday)")
    ax.set_title("Posterior predictive demand by station and scenario\n"
                 "Bars: median. Whiskers: 5th to 95th percentile. Synthetic data.")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "scenario_intervals.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = generate_synthetic(SEED)
    X = design_from_frame(df)
    y = df["refuelling_events"].to_numpy(dtype=float)
    print(f"Synthetic data: {len(df)} station-days, {df['station'].nunique()} stations, "
          f"mean events/day {y.mean():.2f}, mean kg/day {df['kg_demand'].mean():.1f}")

    chains, rates = run_chains(X, y, n_chains=4, n_iter=8000, burn_in=2000, seed=SEED)
    print("Acceptance rates:", [round(r, 3) for r in rates])
    summary = summarise(chains, PARAM_NAMES)
    for row, truth in zip(summary, TRUE_BETA):
        print(f"{row['parameter']:>18}: mean {row['posterior_mean']:+.3f}  sd {row['posterior_sd']:.3f}  "
              f"95% CI [{row['ci_2.5']:+.3f}, {row['ci_97.5']:+.3f}]  true {truth:+.2f}  "
              f"R-hat {row['r_hat']:.4f}  ESS {row['ess']:.0f}")

    flat = chains.reshape(-1, chains.shape[2])
    scen = posterior_predictive(flat)
    print(scen.round(3).to_string(index=False))

    (ROOT / "charts").mkdir(exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)
    df.to_csv(ROOT / "outputs" / "synthetic_station_days.csv", index=False)
    pd.DataFrame(summary).to_csv(ROOT / "outputs" / "posterior_summary.csv", index=False)
    # Thinned posterior draws so the Streamlit demo loads instantly and never
    # reruns MCMC on interaction. Same seed, so the file is reproducible.
    draw_idx = np.random.default_rng(SEED + 11).choice(len(flat), size=2000, replace=False)
    pd.DataFrame(flat[np.sort(draw_idx)], columns=PARAM_NAMES).to_csv(
        ROOT / "outputs" / "posterior_draws.csv", index=False)
    scen.to_csv(ROOT / "outputs" / "scenario_planning.csv", index=False)
    results = {
        "data": "synthetic only; see bayesian_hydrogen/data.py for assumptions",
        "n_station_days": int(len(df)),
        "mean_events_per_day": float(y.mean()),
        "mean_kg_per_day": float(df["kg_demand"].mean()),
        "acceptance_rates": rates,
        "posterior": summary,
        "true_beta": TRUE_BETA.tolist(),
        "scenarios": scen.to_dict(orient="records"),
    }
    (ROOT / "outputs" / "results.json").write_text(json.dumps(results, indent=2))

    chart_posteriors(chains, summary)
    chart_traces(chains)
    chart_autocorrelation(chains)
    chart_scenarios(scen)
    print("Wrote charts/ (4 PNGs) and outputs/ (3 CSVs, results.json)")


if __name__ == "__main__":
    main()
