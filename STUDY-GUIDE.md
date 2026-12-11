# Study Guide: Bayesian Hydrogen Refuelling Demand

## Shortest summary to memorise

> I simulated synthetic daily refuelling events for six corridor stations,
> fitted a Bayesian Poisson regression with a Metropolis-Hastings sampler
> written from scratch in NumPy, checked it with R-hat, ESS, trace plots and
> autocorrelation, recovered the true parameters I had simulated from, then
> pushed posterior draws forward into low, central and high adoption
> scenarios to get the probability that each station exceeds an assumed
> 500 kg/day capacity. Prior times likelihood, normalised, gives posterior.
> MCMC samples from that posterior when the normalising constant is unknown.

Five numbers to carry: 1,080 station-days; acceptance about 0.31; R-hat at
most 1.001; ESS 459 to 1,959; busiest station exceedance probability 0.322,
0.952 and 1.000 under low, central and high adoption.

## Concepts, step by step, in plain words

### 1. Prior: what I believed before seeing the data

A probability distribution over the parameter values, written down before
fitting. In this project the intercept prior is Normal(2.0, 1.0) and each
slope prior is Normal(0.0, 1.0). Plain reading: baseline demand is probably
near exp(2) = 7.4 events a day, and no effect is assumed until the data argue
otherwise. A prior is not a guess to hide; it is an assumption to state.

### 2. Likelihood: how well each parameter value explains the data

For a proposed set of coefficients, the model gives an expected event rate
lambda for every station-day. The Poisson likelihood scores how probable the
observed counts are under those rates. High likelihood means the parameters
fit the observed pattern well.

### 3. Posterior: prior updated by data

Bayes rule says posterior is proportional to prior times likelihood. The
posterior is a full distribution, not a single estimate, so uncertainty is
carried through every later calculation. A 95% credible interval means: given
the model, prior and data, there is 95% probability the parameter lies in
that range. That direct reading is the main practical difference from a
frequentist confidence interval.

### 4. Why MCMC is needed

The posterior has a normalising constant (the evidence) that usually cannot
be computed directly. Markov chain Monte Carlo avoids computing it: it builds
a chain of parameter values that visits regions in proportion to their
posterior probability. After enough steps, the collected values act as a
sample from the posterior.

### 5. Metropolis-Hastings: the accept/reject rule

Repeat thousands of times:

1. Propose a small random step from the current parameter values.
2. Compute the log posterior at the proposal and at the current point.
3. Accept the proposal with probability min(1, exp(new - old)). Better
   proposals are always accepted. Worse proposals are sometimes accepted,
   which is what lets the chain explore instead of getting stuck at one peak.
4. Record the current values, accepted or not.

Step size matters. Too large and nearly everything is rejected (my first
attempt accepted about 4%). Too small and the chain crawls. About 0.31
acceptance worked well here.

### 6. Burn-in, chains and diagnostics

- **Burn-in:** the first 2,000 iterations are discarded while the chain moves
  from its starting point into the typical posterior region.
- **Multiple chains:** four chains start from dispersed points. If they all
  end up describing the same distribution, that is evidence of convergence.
- **Trace plot:** parameter value against iteration. Good traces look like
  fuzzy caterpillars overlapping each other, with no drift or sticking.
- **R-hat:** compares between-chain and within-chain variance. Near 1.000 is
  good; above about 1.01 is a warning. Here the maximum is 1.001.
- **Autocorrelation:** how similar nearby draws are. Slow decay means the
  chain moves slowly and each draw adds little new information.
- **Effective sample size (ESS):** how many independent draws the correlated
  draws are worth. 24,000 kept draws gave ESS between 459 and 1,959 depending
  on the parameter, which is plenty for means and intervals.

### 7. Posterior predictive: from parameters to decisions

For each posterior draw, simulate a future day: scale lambda by the adoption
scenario, draw events from Poisson(lambda), convert to kg with the fill-size
assumption. Repeating over 2,000 draws gives a distribution of demand, and
the share of draws above 500 kg is the exceedance probability. Two sources of
uncertainty are included: not knowing the parameters exactly, and ordinary
day-to-day randomness.

## Maths by hand first

### Bayes rule, small worked example

Suppose before looking at a station I believe there is a 30% chance it is a
high-demand station. A high-demand station has a busy day (more than 20
events) with probability 0.8. A low-demand station has a busy day with
probability 0.1. I then observe a busy day. What is the updated probability
that it is high-demand?

```text
P(high | busy) = P(busy | high) x P(high)
                 / [P(busy | high) x P(high) + P(busy | low) x P(low)]
               = (0.8 x 0.3) / [(0.8 x 0.3) + (0.1 x 0.7)]
               = 0.24 / (0.24 + 0.07)
               = 0.24 / 0.31
               = 0.774
```

One busy day moves belief from 30% to about 77%. That updating, done for
continuous parameters instead of two categories, is the whole of Bayesian
inference.

### Poisson likelihood, one observation by hand

If lambda = 10 events expected and I observe y = 12:

```text
P(y = 12 | lambda = 10) = exp(-10) x 10^12 / 12! = 0.0948
```

In code the log version is used, and the -log(y!) term is dropped because it
is identical for every parameter value, so it cancels in the accept/reject
ratio: `log_likelihood = sum(y * eta - exp(eta))` where eta = log(lambda).

### Metropolis accept/reject, by hand

Current log posterior: -100.0. Proposed log posterior: -101.2.

```text
log alpha = -101.2 - (-100.0) = -1.2
alpha     = exp(-1.2) = 0.301
```

Draw a uniform random number. If it is 0.18, accept the worse proposal
(0.18 is below 0.301). If it is 0.55, reject and stay. If the proposal had
log posterior -99.5 instead, log alpha would be +0.5, alpha is capped at 1,
and the move is always accepted.

### Reading a coefficient on the log scale

Coefficients add on the log scale and multiply on the demand scale. The
weekend coefficient is -0.394, so weekend demand is exp(-0.394) = 0.674 times
weekday demand, about 33% lower. Always exponentiate before explaining an
effect to a non-technical audience.

## Shortest-form syntax to remember

```python
# Priors and log posterior (the whole model in four lines)
PRIOR_MEAN = np.array([2.0, 0.0, 0.0, 0.0])
PRIOR_SD   = np.array([1.0, 1.0, 1.0, 1.0])
log_prior  = -0.5 * np.sum(((beta - PRIOR_MEAN) / PRIOR_SD) ** 2)
log_like   = np.sum(y * (X @ beta) - np.exp(X @ beta))   # Poisson, constant dropped
log_post   = log_prior + log_like

# One Metropolis-Hastings step
proposal = beta + rng.normal(0.0, PROPOSAL_SD)
if np.log(rng.uniform()) < log_posterior(proposal) - log_posterior(beta):
    beta = proposal

# Summarise draws
mean = draws.mean(); lo, hi = np.percentile(draws, [2.5, 97.5])

# Posterior predictive for one station and scenario
lam    = np.exp(draws @ x) * adoption_multiplier
events = rng.poisson(lam)
kg     = events * rng.lognormal(mu, 0.25)
prob_exceeds = np.mean(kg > 500)
```

Key pattern to memorise: work on the log scale, compare differences of log
posteriors, and let the normalising constant cancel.

## Likely interview questions, with model answers

**Why Bayesian rather than ordinary regression?**
The decision needs probabilities, not just estimates: the chance demand
exceeds capacity under each adoption scenario. The posterior and posterior
predictive distributions give that directly, with parameter uncertainty
included. A point forecast plus a separate error assumption would be a weaker
version of the same thing.

**Why is the data synthetic, and is that a weakness?**
Real corridor data were not available, so I simulated from stated assumptions
and labelled it synthetic everywhere. The advantage is that the true
parameters are known, so I can prove the sampler recovers them: all four true
values fell inside their 95% credible intervals. The method transfers to real
data unchanged; the kg values do not, and the README says so plainly.

**Why write MCMC from scratch instead of using PyMC?**
PyMC was not available in the environment, and writing the sampler made every
step inspectable: proposal, log posterior comparison, accept/reject. For a
four-parameter model random-walk Metropolis-Hastings is adequate, as the
diagnostics show. For a hierarchical model I would move to NUTS in PyMC or
Stan, because random walks mix poorly in high dimensions.

**How do you know the chains converged?**
Four chains from dispersed starts, trace plots overlapping with no drift,
R-hat at most 1.001, ESS from 459 to 1,959, and acceptance rates around 0.31.
No single diagnostic is proof, so I report several that fail in different
ways.

**What does a 95% credible interval mean here?**
Given the model, prior and synthetic data, there is 95% probability the
parameter lies in the interval. For the truck flow slope that is [0.585,
0.627]. I can say that sentence directly, which I could not for a frequentist
confidence interval.

**How sensitive are results to the priors?**
The priors are weakly informative: slope SD of 1.0 on the log scale allows
effects far larger than the ones found. With 1,080 observations the likelihood
dominates, so reasonable prior changes would move the posterior very little.
With little data, prior choice would matter more and I would report a
sensitivity check.

**What is the biggest model limitation?**
Poisson forces variance equal to the mean, and stations are independent given
truck flow. Real demand is likely overdispersed and drivers substitute
between stations. The next step is a negative binomial likelihood, then
station random effects in a hierarchical model.

**What would you do with real data first?**
Replace assumed truck flows with counts, replace the adoption multipliers
with a fleet turnover model, check overdispersion, and validate posterior
predictive distributions against held-out station-days before using
exceedance probabilities in an investment case.

**Explain the headline result in one sentence.**
In the synthetic corridor, the busiest station exceeds an assumed 500 kg/day
capacity with probability 0.322 under low adoption and 0.952 under central
adoption, so capacity should be built at the busy end of the corridor first.

## Practise checklist

- [ ] Run `python3 main.py` and `python3 -m unittest discover -s tests -v`.
- [ ] Re-derive the Bayes example above with prior 0.5 instead of 0.3.
- [ ] Change `PROPOSAL_SD` in `bayesian_hydrogen/model.py` by a factor of 3
      each way and watch acceptance rate, ESS and trace plots change.
- [ ] Change one prior SD to 0.1 and see how strongly a tight prior pulls
      the posterior. Then set it back.
- [ ] Change the capacity threshold to 1,000 kg/day and re-read the scenario
      table. Which stations still exceed it, and under which scenario?
- [ ] Add a fifth scenario multiplier of 2.5 in `bayesian_hydrogen/data.py`
      and check the scenario chart updates.
- [ ] Explain out loud, in under a minute: prior, likelihood, posterior,
      accept/reject, R-hat, ESS, posterior predictive.
- [ ] Sketch the negative binomial extension: which line of the likelihood
      changes, and what extra parameter and prior are needed?
