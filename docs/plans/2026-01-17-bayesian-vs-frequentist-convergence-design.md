# Bayesian vs Frequentist Convergence Speed: Design Document

## Overview

Educational demos comparing how Bayesian and Frequentist statistical methods reach conclusions at different rates in clinical trial settings. Target audience: technically comfortable generalists (software engineers, data scientists).

The project produces interactive Observable visualizations suitable for embedding in a blog post, backed by a Python simulation engine.

## Goals

1. Demonstrate **stopping rules** - compare a Bayesian posterior threshold checked after each patient pair with a fixed-sample Fisher test
2. Show **information accumulation** - how beliefs/estimates update with each new data point
3. Compare **decision accuracy at small N** - which method makes better decisions with limited data
4. Present **tradeoffs fairly** - show that Bayesian early stopping has costs (potential error rate inflation)

## Architecture

```
Python simulations → JSON files → Observable notebooks → Blog embed
                                        ↓
                         (or live JS computation for simple cases)
```

### File Structure

```
bayes/
├── simulations/
│   ├── trial_simulator.py    # Core simulation logic
│   ├── run_monte_carlo.py    # Generate Monte Carlo datasets
│   └── output/               # JSON results
├── observable/
│   └── embeds/               # Observable notebook exports or embed codes
└── blog/
    └── assets/               # Static plots, JSON data for blog
```

## Simulation Engine

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `p_treatment` | True success probability for treatment | 0.6 |
| `p_control` | True success probability for control | 0.4 |
| `max_n` | Maximum patients per arm | 100 |
| `prior_alpha` | Beta prior alpha parameter | 1 |
| `prior_beta` | Beta prior beta parameter | 1 |
| `bayesian_threshold` | Posterior probability to stop | 0.95 |
| `frequentist_alpha` | Significance level | 0.05 |

### Per-trial output

Each example records the simulation parameters, a trajectory of interim p-values and posterior probabilities in `steps`, and the stopping sizes and conclusions for both rules. The fixed-sample stopping size equals the planned number of patients per arm for every result. [Example trial with equal success rates](../../simulations/output/example_trial_null_effect.json)

### Key Computations

**Bayesian:** Beta-Binomial model. Prior Beta(α, β) updates to posterior Beta(α + successes, β + failures). P(treatment > control) computed via Monte Carlo sampling from both posteriors.

**Frequentist:** The step-through view plots interim two-sided Fisher exact p-values. The frequentist decision uses only the final p-value, after the planned number of patients have enrolled in each arm. Every trial reaches that sample size for this comparison.

## Interactive Visualizations

### Visualization 1: Parameter Explorer

User adjusts sliders for effect size, prior strength, and sample size. Display shows:
- Bayesian posterior distribution evolution
- Expected stopping time comparison
- Power/error rate tradeoffs

Runs entirely in JavaScript (Beta-Binomial math is lightweight).

### Visualization 2: Step-Through Simulator

Watch a single trial unfold patient-by-patient. Two panels:
- Left: Bayesian posterior P(treatment > control) approaching threshold
- Right: Frequentist p-value trajectory

Controls: play/pause, step forward/back, speed slider, "new trial" button.

An interim p-value can cross the significance threshold and rise again. The fixed-sample test uses the last observation regardless of earlier crossings.

### Visualization 3: Monte Carlo Dashboard

Pre-computed results from thousands of trials. Displays:
- Stopping time distributions (histogram comparing methods)
- Type I error rates (when true effect = 0)
- Type II error rates / power (when true effect > 0)

User filters by effect size to see how comparison changes.

Requires Python pre-computation (10,000+ trials too slow for browser).

## Tradeoffs Coverage

Woven into visualizations rather than separate section:

1. **Parameter Explorer:** Prior sensitivity toggle showing how different priors affect conclusions
2. **Step-Through:** Occasional false positives when Bayesian stops early on null effect
3. **Monte Carlo:** Calibration comparison - at what Bayesian threshold do type I errors match frequentist alpha?

Key message: The "free lunch" is partly about *what question you're answering* (posterior belief vs null hypothesis testing), and partly real efficiency gains that come with some error rate cost if not calibrated.

## Tech Stack

### Python
- `numpy`, `scipy.stats` for Beta distributions and Fisher's exact test
- JSON output for Observable consumption
- Command-line scripts, no web framework

### Observable
- D3.js for custom visualizations
- Observable Plot for simpler charts
- Observable reactivity for parameter binding

## Implementation Order

1. **Trial Simulator Core** - Single trial simulation with patient-by-patient tracking
2. **Step-Through JSON Export** - Generate example trials for Visualization 2
3. **Observable Step-Through** - Patient-by-patient visualization (most pedagogically impactful)
4. **Monte Carlo Runner** - Batch simulation for thousands of trials
5. **Observable Monte Carlo Dashboard** - Histograms and summary stats
6. **Observable Parameter Explorer** - Pure JS implementation
7. **Polish and Blog Integration** - Static exports, embed codes, narrative

## Success Criteria

- Step-through visualization clearly shows Bayesian method reaching conclusion earlier
- Monte Carlo results quantify the stopping time difference across effect sizes
- Tradeoffs are visible but don't dominate the narrative
- All three visualizations embed cleanly in a blog post
