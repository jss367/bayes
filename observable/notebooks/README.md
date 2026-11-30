# Observable Notebooks for Blog Embedding

This directory contains code for embedding Bayesian vs Frequentist visualizations in blog posts.

## Quick Start

From the repository root, run `python3 -m http.server 8000 --bind 127.0.0.1` and open [the embed demo](http://127.0.0.1:8000/observable/embed-test.html) or [the dashboard with the saved simulations](http://127.0.0.1:8000/observable/monte_carlo_dashboard.html).

The Bayesian rule checks for a winner after each patient pair. The fixed-sample rule uses the two-sided Fisher exact test once, after the planned enrollment. A positive result for either method counts a difference in either direction.

With NumPy and SciPy installed, run these commands from the repository root to test the decision rule and regenerate the saved simulations.

```sh
python3 -m unittest discover -s simulations
python3 simulations/run_monte_carlo.py --seed 42
python3 simulations/trial_simulator.py --seed 42 --p-treatment 0.5 --p-control 0.5 --max-n 100 --output simulations/output/example_trial_null_effect.json
python3 simulations/trial_simulator.py --seed 42 --p-treatment 0.6 --p-control 0.4 --max-n 80 --output simulations/output/example_trial_moderate_effect.json
python3 simulations/trial_simulator.py --seed 42 --p-treatment 0.7 --p-control 0.3 --max-n 60 --output simulations/output/example_trial_large_effect.json
```

---

## Option 1: ES Module Import (Recommended)

The simplest approach - works with any modern blog or website.

### Files to copy:
- `framework/trial-simulator.js` - Step-through simulator
- `framework/monte-carlo-dashboard.js` - Monte Carlo dashboard

### In your HTML:
```html
<div id="step-through"></div>
<div id="monte-carlo"></div>

<script type="module">
  import { StepThroughSimulator } from "./trial-simulator.js";
  import { MonteCarloDashboard } from "./monte-carlo-dashboard.js";

  document.getElementById("step-through").appendChild(StepThroughSimulator());
  document.getElementById("monte-carlo").appendChild(MonteCarloDashboard());
</script>
```

### Configuration options:

```js
StepThroughSimulator({
  pTreatment: 0.6,      // Treatment success rate (default: 0.6)
  pControl: 0.4,        // Control success rate (default: 0.4)
  priorStrength: 1,     // Beta prior strength (default: 1)
  bayesianThreshold: 0.95,  // Stopping threshold (default: 0.95)
  maxN: 80              // Max patients per arm (default: 80)
})

MonteCarloDashboard({
  nTrials: 300          // Trials per scenario (default: 300)
})
```

---

## Option 2: Observable Framework

If your blog uses [Observable Framework](https://observablehq.com/framework/):

1. Copy files to `src/components/`:
   - `framework/trial-simulator.js`
   - `framework/monte-carlo-dashboard.js`

2. In your markdown file:

~~~md
# Bayesian vs Frequentist Convergence

```js
import { StepThroughSimulator } from "./components/trial-simulator.js"
import { MonteCarloDashboard } from "./components/monte-carlo-dashboard.js"
```

## Step-Through Simulator

Watch a single trial unfold:

```js
StepThroughSimulator()
```

## Monte Carlo Analysis

Aggregate results from hundreds of trials:

```js
MonteCarloDashboard()
```
~~~

---

## Option 3: Iframe Embed

Use the standalone HTML files directly:

```html
<iframe
  src="https://your-site.com/bayes/observable/step_through.html"
  width="100%"
  height="900"
  frameborder="0"
  style="border-radius: 8px;">
</iframe>
```

---

## Option 4: observablehq.com Notebook

To create a notebook on observablehq.com:

1. Go to [observablehq.com](https://observablehq.com)
2. Create a new notebook
3. Copy cells from `step-through-cells.js`
4. Uncomment the cell code (remove `//` prefixes)
5. Each `// CELL N:` section becomes a separate cell

Then embed via iframe:
```html
<iframe width="100%" height="800" frameborder="0"
  src="https://observablehq.com/embed/@username/notebook-name">
</iframe>
```

---

## File Structure

```
observable/
├── step_through.html              # Standalone visualization (full features)
├── monte_carlo_dashboard.html     # Standalone dashboard (full features)
├── embed-test.html                # Test page for ES modules
└── notebooks/
    ├── README.md                  # This file
    ├── step-through-cells.js      # Observable notebook cells
    └── framework/
        ├── trial-simulator.js     # ES module: step-through
        └── monte-carlo-dashboard.js  # ES module: dashboard
```

## Dependencies

The ES modules load D3.js from CDN:
```js
import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7/+esm";
```

No npm install required - works directly in browsers.
