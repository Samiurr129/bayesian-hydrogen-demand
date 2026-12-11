# Bayesian Hydrogen Refuelling Demand Model

Estimating hydrogen refuelling demand along a UK freight corridor under
uncertainty, with posterior intervals and scenario planning output.

**Author:** Samiur Rahman, Doctoral Researcher, University of Gloucestershire.
Research interests: supply chain, machine learning, explainable AI, hydrogen
freight and Net Zero.

**Data status, stated plainly:** every number in this project comes from
synthetic data generated in the code from the assumptions below. No real
corridor, station, traffic or sales data were used, and no result here is a
measurement of, or a forecast for, any real place. The project is a working
demonstration of method. It connects in theme to my doctoral research on
hydrogen freight readiness (HyReady), where demand uncertainty along freight
corridors is one of the planning problems; it does not report thesis results.

## Demo

An interactive Streamlit app explores the fitted model: choose an adoption
scenario (or set the multiplier yourself), pick a station, change capacity,
truck flow, month and weekend, and the KPI cards and Plotly charts update from
2,000 precomputed posterior draws. The app never reruns MCMC, so it responds
instantly. Because it simulates from thinned draws with its own seed, demo
values differ very slightly from the results table below (for example Station
C central mean demand shows about 899 kg/day in the app against 890 kg/day in
the table). All data remain synthetic.

![Demo, central adoption](assets/demo-central.png)

![Demo, results table and interpretation](assets/demo-results.png)

Switching adoption scenario updates every KPI and chart:

![Scenario switch animation](assets/demo-scenario-switch.gif)

High adoption view:

![Demo, high adoption](assets/demo-high.png)

### How to run the demo

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py
```

Then open the local address Streamlit prints (usually
http://localhost:8501). The app is also deploy-ready for Streamlit Community
Cloud: `streamlit_app.py` sits at the repository root, dependencies are in
`requirements.txt`, and the theme is set in `.streamlit/config.toml`. It has
not been deployed.

## Problem

A hydrogen refuelling station is expensive to build and slow to expand. Build
too small and trucks queue or turn away. Build too large and capital sits
idle. A single point forecast hides the risk in that decision. What a planner
needs is a distribution: how likely is demand to exceed the capacity we can
afford, under low, central and high adoption of hydrogen trucks?

Bayesian inference answers that kind of question directly. It produces a
posterior distribution for each model parameter and a posterior predictive
distribution for future demand, so capacity questions become probabilities.

## Business relevance

- **Capacity planning:** the probability that daily demand exceeds an assumed
  station capacity, by station and by adoption scenario.
- **Phased investment:** which stations need capacity first, and which can
  wait until adoption is clearer.
- **Risk communication:** intervals and exceedance probabilities are easier to
  defend in an investment case than a single forecast with no error bars.
- **Net Zero freight planning:** corridor infrastructure has to be sized
  before demand is certain, so planning under uncertainty is the core skill.

## Approach

1. **Synthetic data.** Six labelled stations (A to F) at 55 km spacing over
   180 days give 1,080 station-days. Assumed truck flows range from 750 to
   2,100 trucks per day by station. Daily refuelling events are drawn from a
   Poisson distribution whose rate depends on truck flow, weekend and a
   monthly adoption trend. Mean fill size is assumed to be 28 kg. In the
   generated data the mean is 10.00 events and 278.0 kg per station-day.
2. **Model.** Bayesian Poisson regression:

   ```text
   events_i ~ Poisson(lambda_i)
   log(lambda_i) = intercept + b_flow * z(log truck flow)
                   + b_weekend * weekend + b_trend * (month - 3)
   ```

3. **Inference from scratch.** PyMC was not available in the build
   environment, so the sampler is a random-walk Metropolis-Hastings
   implementation in NumPy (`bayesian_hydrogen/model.py`), with R-hat,
   effective sample size and autocorrelation also written from scratch
   (`bayesian_hydrogen/diagnostics.py`). Four chains, 8,000 iterations each,
   first 2,000 discarded as burn-in, seed fixed at 42.
4. **Scenario planning.** Posterior draws are pushed forward to a weekday in
   month 6 under three adoption multipliers (low 0.5, central 1.0, high 1.8).
   For each draw, events come from Poisson(lambda) and kg demand is events
   multiplied by a lognormal daily mean fill size. This mixes parameter
   uncertainty with day-to-day randomness.

## Priors and assumptions

Priors, stated before fitting and weakly informative on the log scale:

| Parameter | Prior | Reading |
|---|---|---|
| Intercept | Normal(2.0, 1.0) | Baseline near exp(2) = 7.4 events per day |
| Each slope | Normal(0.0, 1.0) | A slope of 1 already multiplies demand by e (about 2.72) |

Synthetic data assumptions (all chosen for the simulation, none measured):

- Station truck flows: 900, 1,400, 2,100, 1,800, 1,200 and 750 trucks per day.
- True effects used to simulate: intercept 2.20, truck flow slope 0.60,
  weekend effect -0.40, trend 0.15 per month. Because the truth is known,
  parameter recovery can be checked honestly.
- Mean fill 28 kg, with the daily mean fill varying lognormally
  (sigma 0.25), representing day-to-day vehicle mix.
- Assumed station capacity for the planning question: 500 kg per day.
- Adoption scenarios are simple multipliers on the event rate: 0.5, 1.0, 1.8.

## Key findings (from the actual run, synthetic data)

Posterior summary, 4 chains pooled (24,000 kept draws):

| Parameter | Posterior mean | SD | 95% credible interval | True value | R-hat | ESS |
|---|---|---|---|---|---|---|
| Intercept | 2.194 | 0.013 | [2.168, 2.218] | 2.20 | 1.000 | 741 |
| Log truck flow (z) | 0.606 | 0.011 | [0.585, 0.627] | 0.60 | 1.000 | 1,959 |
| Weekend | -0.394 | 0.024 | [-0.440, -0.346] | -0.40 | 1.001 | 459 |
| Trend per month | 0.145 | 0.006 | [0.134, 0.157] | 0.15 | 1.000 | 1,462 |

- The sampler recovers all four true values, and every true value sits inside
  its 95% credible interval. That is the first check any Bayesian model on
  simulated data should pass.
- Reading the effects multiplicatively: a one standard deviation rise in log
  truck flow multiplies expected events by exp(0.606) = 1.83 (about 83%
  higher). Weekend demand is exp(-0.394) = 0.67 of weekday demand (about 33%
  lower). The trend multiplies demand by exp(0.145) = 1.16 per month (about
  16% monthly growth in the synthetic world).
- Diagnostics are healthy: acceptance rates 0.308 to 0.317 across chains,
  R-hat at most 1.001, and effective sample sizes from 459 to 1,959. The
  weekend effect mixes slowest, which the autocorrelation chart shows.

Scenario planning, weekday in month 6 (full table in
`outputs/scenario_planning.csv`):

| Scenario | Corridor mean demand | Busiest station (C) mean | P(Station C exceeds 500 kg/day) |
|---|---|---|---|
| Low adoption (x0.5) | 1,388 kg/day | 451 kg/day | 0.322 |
| Central adoption (x1.0) | 2,767 kg/day | 890 kg/day | 0.952 |
| High adoption (x1.8) | 4,984 kg/day | 1,611 kg/day | 1.000 |

- Even under low adoption, the busiest synthetic station exceeds the assumed
  500 kg/day capacity on about 32% of weekdays. Under central adoption the
  probability is about 95%, so a 500 kg/day build at that location would be
  undersized in this synthetic world.
- The quietest station (F) stays below capacity with probability 0.998 under
  central adoption (exceedance probability 0.002), so capacity money belongs
  at the busy end of the corridor first. That ranking, not the exact kg
  values, is the planning output that transfers to real data.

## Charts

![Posterior distributions](charts/posterior_distributions.png)

![Trace plots](charts/trace_plots.png)

![Autocorrelation](charts/autocorrelation.png)

![Scenario intervals](charts/scenario_intervals.png)

## How to run

```bash
pip install -r requirements.txt
python3 main.py
python3 -m unittest discover -s tests -v
```

`main.py` regenerates the synthetic data, refits the model, and rewrites
`charts/` (4 titled PNGs) and `outputs/` (`synthetic_station_days.csv`,
`posterior_summary.csv`, `posterior_draws.csv`, `scenario_planning.csv`,
`results.json`). The run
takes about 6 seconds. The five tests check the data shape and labelling,
that the log posterior is higher at the true values than far away, that MCMC
recovers the known parameters within 0.20, that R-hat and ESS pass their
thresholds, and that scenarios order low, central, high.

## Project structure

```text
main.py                        Entry point: data, fit, scenarios, charts
streamlit_app.py               Interactive demo (precomputed posterior draws)
assets/                        Real screenshots and animation of the demo
bayesian_hydrogen/data.py      Synthetic data and stated assumptions
bayesian_hydrogen/model.py     Priors, likelihood, Metropolis-Hastings sampler
bayesian_hydrogen/diagnostics.py  R-hat, ESS, autocorrelation, summary
tests/test_model.py            Five smoke tests (unittest)
charts/                        Posterior, trace, autocorrelation, scenario PNGs
outputs/                       CSV and JSON results from the run
STUDY-GUIDE.md                 Plain-words guide to the method and the code
```

## Limitations

- The data are synthetic. Real corridor planning needs measured truck flows,
  fleet adoption evidence and observed fill sizes, none of which are here.
- Poisson assumes variance equal to the mean. Real station demand is often
  overdispersed, so a negative binomial model would be the next step.
- Stations are treated as independent given truck flow. In reality, drivers
  choose between nearby stations, so demand spills over when one is full.
- The adoption scenarios are multipliers, not a fleet turnover model. They
  show sensitivity, not a prediction of adoption timing.
- The daily mean fill size varies as a single lognormal draw, which makes kg
  intervals wider than averaging fill sizes truck by truck would.
- A random-walk sampler is fine for four parameters. A hierarchical model
  with station random effects, or many more covariates, would justify a
  gradient-based sampler such as NUTS in PyMC or Stan.

## What I learned

- Writing Metropolis-Hastings by hand makes the accept/reject step concrete:
  propose, compare posterior densities on the log scale, accept with
  probability equal to the ratio. Proposal step size is the practical tuning
  knob; my first attempt accepted only about 4% of proposals, and shrinking
  the step brought acceptance to about 0.31 with far better mixing.
- Diagnostics are not decoration. R-hat, ESS and autocorrelation each answer
  a different question: do chains agree, how much independent information is
  there, and how slowly does the sampler move.
- Posterior predictive simulation is where the model becomes a planning tool,
  because it turns parameter uncertainty into a probability a decision maker
  can act on.
- Simulating from known truth first is the honest way to build: if the model
  cannot recover parameters it invented, it cannot be trusted on real data.

## Licence

MIT. See `LICENSE`.
