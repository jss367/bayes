// Observable Framework component for Monte Carlo Dashboard
// Usage: import {MonteCarlosDashboard} from "./components/monte-carlo-dashboard.js"

import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7/+esm";

// Trial Simulator (same as trial-simulator.js)
class TrialSimulator {
  constructor(params = {}) {
    this.pTreatment = params.pTreatment ?? 0.6;
    this.pControl = params.pControl ?? 0.4;
    this.maxN = params.maxN ?? 100;
    this.priorAlpha = params.priorStrength ?? 1;
    this.priorBeta = params.priorStrength ?? 1;
    this.bayesianThreshold = params.bayesianThreshold ?? 0.95;
    this.frequentistAlpha = 0.05;
    this.nSamples = 5000;
  }

  sampleBeta(alpha, beta) {
    const gammaA = this.sampleGamma(alpha);
    const gammaB = this.sampleGamma(beta);
    return gammaA / (gammaA + gammaB);
  }

  sampleGamma(shape) {
    if (shape < 1) return this.sampleGamma(shape + 1) * Math.pow(Math.random(), 1 / shape);
    const d = shape - 1/3;
    const c = 1 / Math.sqrt(9 * d);
    while (true) {
      let x, v;
      do {
        x = this.randomNormal();
        v = 1 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const u = Math.random();
      if (u < 1 - 0.0331 * (x * x) * (x * x)) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }

  randomNormal() {
    const u1 = Math.random();
    const u2 = Math.random();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  posteriorProbTreatmentBetter(tAlpha, tBeta, cAlpha, cBeta) {
    let count = 0;
    for (let i = 0; i < this.nSamples; i++) {
      if (this.sampleBeta(tAlpha, tBeta) > this.sampleBeta(cAlpha, cBeta)) count++;
    }
    return count / this.nSamples;
  }

  fisherExactTest(a, b, c, d) {
    const n = a + b + c + d;
    const row1 = a + b, row2 = c + d, col1 = a + c;
    const logFactorial = (n) => { if (n <= 1) return 0; let r = 0; for (let i = 2; i <= n; i++) r += Math.log(i); return r; };
    const logProbTable = (a, b, c, d) => logFactorial(a+b) + logFactorial(c+d) + logFactorial(a+c) + logFactorial(b+d) - logFactorial(n) - logFactorial(a) - logFactorial(b) - logFactorial(c) - logFactorial(d);
    const observedProb = Math.exp(logProbTable(a, b, c, d));
    let pValue = 0;
    for (let i = Math.max(0, col1 - row2); i <= Math.min(row1, col1); i++) {
      const newB = row1 - i, newC = col1 - i, newD = row2 - col1 + i;
      if (newB >= 0 && newC >= 0 && newD >= 0) {
        const prob = Math.exp(logProbTable(i, newB, newC, newD));
        if (prob <= observedProb + 1e-10) pValue += prob;
      }
    }
    return Math.min(1, pValue);
  }

  runTrial() {
    let tSucc = 0, tFail = 0, cSucc = 0, cFail = 0;
    let bayesianStopped = null;

    for (let n = 1; n <= this.maxN; n++) {
      if (Math.random() < this.pTreatment) tSucc++; else tFail++;
      if (Math.random() < this.pControl) cSucc++; else cFail++;

      if (bayesianStopped === null) {
        const tAlpha = this.priorAlpha + tSucc, tBeta = this.priorBeta + tFail;
        const cAlpha = this.priorAlpha + cSucc, cBeta = this.priorBeta + cFail;
        const posteriorProb = this.posteriorProbTreatmentBetter(tAlpha, tBeta, cAlpha, cBeta);
        if (posteriorProb >= this.bayesianThreshold || posteriorProb <= 1 - this.bayesianThreshold) {
          bayesianStopped = n;
        }
      }
    }

    const frequentistSignificant = this.fisherExactTest(tSucc, tFail, cSucc, cFail) < this.frequentistAlpha;
    return {
      bayesianStopped: bayesianStopped || this.maxN,
      frequentistStopped: this.maxN,
      bayesianDetected: bayesianStopped !== null,
      frequentistDetected: frequentistSignificant
    };
  }
}

// Run Monte Carlo simulation
function runMonteCarlo(pTreatment, pControl, nTrials = 300) {
  const results = [];
  for (let i = 0; i < nTrials; i++) {
    results.push(new TrialSimulator({ pTreatment, pControl }).runTrial());
  }
  return summarizeMonteCarlo(pTreatment, pControl, results);
}

// Same as runMonteCarlo, but yields to the event loop between small chunks of
// trials so the page stays responsive. Returns null if `isCancelled()` becomes true.
async function runMonteCarloAsync(pTreatment, pControl, nTrials = 300, { isCancelled = () => false, chunkMs = 16 } = {}) {
  const results = [];
  while (results.length < nTrials) {
    const start = performance.now();
    do {
      results.push(new TrialSimulator({ pTreatment, pControl }).runTrial());
    } while (results.length < nTrials && performance.now() - start < chunkMs);
    await new Promise(r => setTimeout(r, 0));
    if (isCancelled()) return null;
  }
  return summarizeMonteCarlo(pTreatment, pControl, results);
}

function summarizeMonteCarlo(pTreatment, pControl, results) {
  const nTrials = results.length;
  const bayesianStops = results.map(r => r.bayesianStopped);
  const frequentistStops = results.map(r => r.frequentistStopped);
  const bayesianPositive = results.filter(r => r.bayesianDetected).length;
  const frequentistPositive = results.filter(r => r.frequentistDetected).length;

  const mean = arr => arr.reduce((a, b) => a + b, 0) / arr.length;

  return {
    pTreatment,
    pControl,
    trueEffect: pTreatment - pControl,
    isNull: Math.abs(pTreatment - pControl) < 0.01,
    nTrials,
    bayesianStops,
    frequentistStops,
    bayesianMeanStop: mean(bayesianStops),
    frequentistMeanStop: mean(frequentistStops),
    bayesianPositiveRate: bayesianPositive / nTrials,
    frequentistPositiveRate: frequentistPositive / nTrials,
  };
}

// Main component function
export function MonteCarloDashboard(options = {}) {
  const container = document.createElement("div");
  container.style.fontFamily = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";

  const margin = { top: 20, right: 20, bottom: 40, left: 50 };
  const width = 380;
  const height = 220;

  // Scenarios
  const scenarios = [
    { pTreatment: 0.5, pControl: 0.5, label: "Null (50% vs 50%)" },
    { pTreatment: 0.55, pControl: 0.45, label: "Small (+10%)" },
    { pTreatment: 0.6, pControl: 0.4, label: "Moderate (+20%)" },
    { pTreatment: 0.7, pControl: 0.3, label: "Large (+40%)" },
  ];

  let data = null;
  let selectedIndex = 2; // Start with moderate
  let currentRun = 0;

  container.innerHTML = `
    <style>
      .mc-scenarios { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 20px; }
      .mc-scenario { padding: 10px 16px; border: 2px solid #eee; border-radius: 6px; cursor: pointer; font-size: 13px; background: white; }
      .mc-scenario:hover { border-color: #3498db; }
      .mc-scenario.active { border-color: #3498db; background: #ebf5fb; }
      .mc-scenario.null { border-left: 4px solid #e74c3c; }
      .mc-scenario.positive { border-left: 4px solid #27ae60; }
      .mc-cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-bottom: 20px; }
      @media (max-width: 700px) { .mc-cards { grid-template-columns: repeat(2, 1fr); } }
      .mc-card { background: #f8f9fa; padding: 15px; border-radius: 8px; }
      .mc-card-label { font-size: 11px; color: #666; text-transform: uppercase; margin-bottom: 5px; }
      .mc-card-value { font-size: 24px; font-weight: 600; }
      .mc-card-value.bayesian { color: #3498db; }
      .mc-card-value.frequentist { color: #e74c3c; }
      .mc-card-value.positive { color: #27ae60; }
      .mc-charts { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }
      @media (max-width: 700px) { .mc-charts { grid-template-columns: 1fr; } }
      .mc-chart { background: #f8f9fa; border-radius: 8px; padding: 15px; }
      .mc-chart-title { font-weight: 600; margin-bottom: 10px; font-size: 14px; }
      .mc-legend { display: flex; gap: 20px; justify-content: center; margin-top: 10px; font-size: 12px; }
      .mc-legend-item { display: flex; align-items: center; gap: 5px; }
      .mc-legend-color { width: 12px; height: 12px; border-radius: 2px; }
      .mc-insight { background: #fff9e6; border-left: 4px solid #f1c40f; padding: 15px; border-radius: 0 8px 8px 0; }
      .mc-insight h4 { margin: 0 0 8px 0; font-size: 12px; color: #666; text-transform: uppercase; }
      .mc-insight p { margin: 0; line-height: 1.5; }
      .mc-loading { text-align: center; padding: 40px; color: #666; }
    </style>

    <div class="mc-scenarios" id="scenarios"></div>
    <div class="mc-cards" id="cards">
      <div class="mc-card"><div class="mc-card-label">True Effect</div><div class="mc-card-value" id="card-effect">—</div></div>
      <div class="mc-card"><div class="mc-card-label">Bayesian Mean Stop</div><div class="mc-card-value bayesian" id="card-bayes">—</div></div>
      <div class="mc-card"><div class="mc-card-label">Fixed Sample Size</div><div class="mc-card-value frequentist" id="card-freq">—</div></div>
      <div class="mc-card"><div class="mc-card-label">Patients Saved</div><div class="mc-card-value positive" id="card-saved">—</div></div>
    </div>
    <div class="mc-charts">
      <div class="mc-chart">
        <div class="mc-chart-title">Stopping Time Distribution</div>
        <div id="chart-hist"></div>
        <div class="mc-legend">
          <div class="mc-legend-item"><div class="mc-legend-color" style="background:#3498db;"></div>Bayesian</div>
          <div class="mc-legend-item"><div class="mc-legend-color" style="background:#e74c3c;"></div>Frequentist</div>
        </div>
      </div>
      <div class="mc-chart">
        <div class="mc-chart-title" id="rates-title">Detection Rate</div>
        <div id="chart-rates"></div>
      </div>
    </div>
    <div class="mc-insight">
      <h4>Key Insight</h4>
      <p id="insight">Running simulations...</p>
    </div>
  `;

  function renderScenarios() {
    const div = container.querySelector("#scenarios");
    div.innerHTML = scenarios.map((s, i) => `
      <button class="mc-scenario ${s.pTreatment === s.pControl ? 'null' : 'positive'} ${i === selectedIndex ? 'active' : ''}"
              data-index="${i}">${s.label}</button>
    `).join("");

    div.querySelectorAll(".mc-scenario").forEach(btn => {
      btn.onclick = async () => {
        selectedIndex = parseInt(btn.dataset.index);
        renderScenarios();
        await runAndRender();
      };
    });
  }

  async function runAndRender() {
    const s = scenarios[selectedIndex];
    const runId = ++currentRun;
    container.querySelector("#insight").textContent = "Running simulation...";

    // Run in yielded chunks so the UI stays responsive; a newer run cancels this one
    const result = await runMonteCarloAsync(s.pTreatment, s.pControl, options.nTrials ?? 300,
      { isCancelled: () => runId !== currentRun });
    if (!result) return;

    data = result;
    render();
  }

  function render() {
    const d = data;
    const effect = (d.trueEffect * 100).toFixed(0);
    const saved = d.frequentistMeanStop - d.bayesianMeanStop;

    container.querySelector("#card-effect").textContent = d.isNull ? "0%" : (effect > 0 ? "+" : "") + effect + "%";
    container.querySelector("#card-bayes").textContent = d.bayesianMeanStop.toFixed(1);
    container.querySelector("#card-freq").textContent = d.frequentistMeanStop.toFixed(1);
    container.querySelector("#card-saved").textContent = saved > 0 ? saved.toFixed(1) : "—";

    container.querySelector("#rates-title").textContent = d.isNull ? "False Positive Rate" : "Positive Rate (Either Direction)";

    renderHistogram();
    renderRates();
    renderInsight();
  }

  function renderHistogram() {
    const chartDiv = container.querySelector("#chart-hist");
    chartDiv.innerHTML = "";

    const svg = d3.select(chartDiv).append("svg").attr("viewBox", `0 0 ${width} ${height}`);
    const g = svg.append("g");

    const allStops = [...data.bayesianStops, ...data.frequentistStops];
    const maxStop = Math.max(...allStops);
    const binWidth = Math.ceil(maxStop / 12);

    const x = d3.scaleLinear().domain([0, maxStop + binWidth]).range([margin.left, width - margin.right]);
    const histogram = d3.histogram().domain(x.domain()).thresholds(d3.range(0, maxStop + binWidth * 2, binWidth));

    const bayesBins = histogram(data.bayesianStops);
    const freqBins = histogram(data.frequentistStops);
    const maxCount = Math.max(d3.max(bayesBins, d => d.length), d3.max(freqBins, d => d.length));

    const y = d3.scaleLinear().domain([0, maxCount]).range([height - margin.bottom, margin.top]);

    g.append("g").attr("transform", `translate(0,${height - margin.bottom})`).call(d3.axisBottom(x).ticks(6));
    g.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(4));

    const barWidth = (x(binWidth) - x(0)) * 0.4;

    g.selectAll(".bar-bayes").data(bayesBins).enter().append("rect")
      .attr("x", d => x(d.x0) + (x(binWidth) - x(0)) * 0.05)
      .attr("y", d => y(d.length))
      .attr("width", barWidth)
      .attr("height", d => height - margin.bottom - y(d.length))
      .attr("fill", "#3498db").attr("opacity", 0.7);

    g.selectAll(".bar-freq").data(freqBins).enter().append("rect")
      .attr("x", d => x(d.x0) + (x(binWidth) - x(0)) * 0.5)
      .attr("y", d => y(d.length))
      .attr("width", barWidth)
      .attr("height", d => height - margin.bottom - y(d.length))
      .attr("fill", "#e74c3c").attr("opacity", 0.7);

    // Mean lines
    g.append("line")
      .attr("x1", x(data.bayesianMeanStop)).attr("x2", x(data.bayesianMeanStop))
      .attr("y1", margin.top).attr("y2", height - margin.bottom)
      .attr("stroke", "#2980b9").attr("stroke-width", 2).attr("stroke-dasharray", "5,5");

    g.append("line")
      .attr("x1", x(data.frequentistMeanStop)).attr("x2", x(data.frequentistMeanStop))
      .attr("y1", margin.top).attr("y2", height - margin.bottom)
      .attr("stroke", "#c0392b").attr("stroke-width", 2).attr("stroke-dasharray", "5,5");
  }

  function renderRates() {
    const chartDiv = container.querySelector("#chart-rates");
    chartDiv.innerHTML = "";

    const svg = d3.select(chartDiv).append("svg").attr("viewBox", `0 0 ${width} ${height}`);
    const g = svg.append("g");

    const rates = [
      { label: "Bayesian", rate: data.bayesianPositiveRate, color: "#3498db" },
      { label: "Frequentist", rate: data.frequentistPositiveRate, color: "#e74c3c" }
    ];

    const x = d3.scaleBand().domain(rates.map(d => d.label)).range([margin.left, width - margin.right]).padding(0.4);
    const y = d3.scaleLinear().domain([0, 1]).range([height - margin.bottom, margin.top]);

    g.append("g").attr("transform", `translate(0,${height - margin.bottom})`).call(d3.axisBottom(x));
    g.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d => (d*100)+"%"));

    // 5% reference for null
    if (data.isNull) {
      g.append("line")
        .attr("x1", margin.left).attr("x2", width - margin.right)
        .attr("y1", y(0.05)).attr("y2", y(0.05))
        .attr("stroke", "#27ae60").attr("stroke-dasharray", "5,5").attr("stroke-width", 2);
      g.append("text")
        .attr("x", width - margin.right - 5).attr("y", y(0.05) - 5)
        .attr("text-anchor", "end").attr("font-size", "10px").attr("fill", "#27ae60")
        .text("5% nominal");
    }

    g.selectAll(".bar").data(rates).enter().append("rect")
      .attr("x", d => x(d.label))
      .attr("y", d => y(d.rate))
      .attr("width", x.bandwidth())
      .attr("height", d => height - margin.bottom - y(d.rate))
      .attr("fill", d => d.color).attr("opacity", 0.8);

    g.selectAll(".label").data(rates).enter().append("text")
      .attr("x", d => x(d.label) + x.bandwidth() / 2)
      .attr("y", d => y(d.rate) - 5)
      .attr("text-anchor", "middle").attr("font-size", "12px").attr("font-weight", "600")
      .attr("fill", d => d.color)
      .text(d => (d.rate * 100).toFixed(0) + "%");
  }

  function renderInsight() {
    const rate = data.isNull ? "false-positive" : "positive";
    const saved = (data.frequentistMeanStop - data.bayesianMeanStop).toFixed(1);
    const bayes = (data.bayesianPositiveRate * 100).toFixed(1);
    const fisher = (data.frequentistPositiveRate * 100).toFixed(1);
    const text = `The Bayesian rule used ${saved} fewer patients per arm on average. ` +
      `The ${rate} rates were ${bayes}% for Bayesian early stopping and ${fisher}% for the fixed-sample Fisher test.`;
    container.querySelector("#insight").textContent = text;
  }

  // Initialize
  renderScenarios();
  runAndRender();

  return container;
}

export { TrialSimulator, runMonteCarlo, runMonteCarloAsync };
