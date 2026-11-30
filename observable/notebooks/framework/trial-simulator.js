// Observable Framework component for Bayesian vs Frequentist visualization
// Usage: import {StepThroughSimulator} from "./components/trial-simulator.js"

import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7/+esm";

// Trial Simulator Class
class TrialSimulator {
  constructor(params = {}) {
    this.pTreatment = params.pTreatment ?? 0.6;
    this.pControl = params.pControl ?? 0.4;
    this.maxN = params.maxN ?? 80;
    this.priorAlpha = params.priorStrength ?? 1;
    this.priorBeta = params.priorStrength ?? 1;
    this.bayesianThreshold = params.bayesianThreshold ?? 0.95;
    this.frequentistAlpha = 0.05;
    this.nSamples = 8000;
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

    const logFactorial = (n) => {
      if (n <= 1) return 0;
      let result = 0;
      for (let i = 2; i <= n; i++) result += Math.log(i);
      return result;
    };

    const logProbTable = (a, b, c, d) => {
      return logFactorial(a + b) + logFactorial(c + d) +
             logFactorial(a + c) + logFactorial(b + d) -
             logFactorial(n) - logFactorial(a) -
             logFactorial(b) - logFactorial(c) - logFactorial(d);
    };

    const observedProb = Math.exp(logProbTable(a, b, c, d));
    let pValue = 0;
    const minA = Math.max(0, col1 - row2);
    const maxA = Math.min(row1, col1);

    for (let i = minA; i <= maxA; i++) {
      const newB = row1 - i, newC = col1 - i, newD = row2 - col1 + i;
      if (newB >= 0 && newC >= 0 && newD >= 0) {
        const prob = Math.exp(logProbTable(i, newB, newC, newD));
        if (prob <= observedProb + 1e-10) pValue += prob;
      }
    }
    return Math.min(1, pValue);
  }

  runTrial() {
    const steps = [];
    let tSucc = 0, tFail = 0, cSucc = 0, cFail = 0;
    let bayesianStopped = null;

    for (let n = 1; n <= this.maxN; n++) {
      if (Math.random() < this.pTreatment) tSucc++; else tFail++;
      if (Math.random() < this.pControl) cSucc++; else cFail++;

      const tAlpha = this.priorAlpha + tSucc;
      const tBeta = this.priorBeta + tFail;
      const cAlpha = this.priorAlpha + cSucc;
      const cBeta = this.priorBeta + cFail;

      const posteriorProb = this.posteriorProbTreatmentBetter(tAlpha, tBeta, cAlpha, cBeta);
      const pValue = this.fisherExactTest(tSucc, tFail, cSucc, cFail);

      steps.push({ n, posteriorProb, pValue, tSucc, tFail, cSucc, cFail });

      if (!bayesianStopped && (posteriorProb >= this.bayesianThreshold || posteriorProb <= 1 - this.bayesianThreshold)) {
        bayesianStopped = n;
      }
    }

    return {
      params: {
        pTreatment: this.pTreatment,
        pControl: this.pControl,
        bayesianThreshold: this.bayesianThreshold,
        maxN: this.maxN
      },
      steps,
      bayesianStopped,
      frequentistStopped: this.maxN,
      frequentistSignificant: steps[steps.length - 1].pValue < this.frequentistAlpha
    };
  }
}

// Main component function
export function StepThroughSimulator(options = {}) {
  const container = document.createElement("div");
  container.style.fontFamily = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";

  // State
  let params = {
    pTreatment: options.pTreatment ?? 0.6,
    pControl: options.pControl ?? 0.4,
    priorStrength: options.priorStrength ?? 1,
    bayesianThreshold: options.bayesianThreshold ?? 0.95,
    maxN: options.maxN ?? 80
  };
  let trial = null;
  let currentStep = 0;
  let isPlaying = false;
  let playInterval = null;

  // Chart dimensions
  const margin = { top: 20, right: 30, bottom: 40, left: 50 };
  const width = 400;
  const height = 250;

  // Initial slider values from the configured rates
  const initT = Math.round(params.pTreatment * 100);
  const initC = Math.round(params.pControl * 100);
  const initEffect = initT - initC;

  // Build UI
  container.innerHTML = `
    <style>
      .sim-controls { display: flex; gap: 10px; margin-bottom: 15px; flex-wrap: wrap; }
      .sim-btn { padding: 8px 16px; border: none; border-radius: 4px; cursor: pointer; font-size: 13px; }
      .sim-btn-primary { background: #3498db; color: white; }
      .sim-btn-secondary { background: #95a5a6; color: white; }
      .sim-btn-success { background: #27ae60; color: white; }
      .sim-status { padding: 12px; border-radius: 6px; text-align: center; margin-bottom: 15px; }
      .sim-charts { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
      @media (max-width: 700px) { .sim-charts { grid-template-columns: 1fr; } }
      .sim-chart { background: #f8f9fa; border-radius: 8px; padding: 15px; }
      .sim-chart-title { font-weight: 600; margin-bottom: 10px; font-size: 14px; }
      .sim-params { display: flex; gap: 20px; flex-wrap: wrap; margin-bottom: 15px; padding: 15px; background: #f8f9fa; border-radius: 8px; }
      .sim-param { display: flex; flex-direction: column; gap: 4px; }
      .sim-param label { font-size: 11px; color: #666; }
      .sim-param input { width: 120px; }
      .sim-presets { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 15px; }
      .sim-preset { padding: 6px 12px; font-size: 12px; border: 1px solid #ddd; border-radius: 4px; background: white; cursor: pointer; }
      .sim-preset:hover { border-color: #3498db; }
    </style>

    <div class="sim-presets">
      <button class="sim-preset" data-t="50" data-c="50">Null Effect</button>
      <button class="sim-preset" data-t="55" data-c="45">Small (+10%)</button>
      <button class="sim-preset" data-t="60" data-c="40">Moderate (+20%)</button>
      <button class="sim-preset" data-t="70" data-c="30">Large (+40%)</button>
    </div>

    <div class="sim-params">
      <div class="sim-param">
        <label>Treatment: <span id="param-t-val">${initT}%</span></label>
        <input type="range" id="param-t" min="10" max="90" value="${initT}" step="5">
      </div>
      <div class="sim-param">
        <label>Control: <span id="param-c-val">${initC}%</span></label>
        <input type="range" id="param-c" min="10" max="90" value="${initC}" step="5">
      </div>
      <div class="sim-param">
        <label>Effect: <span id="param-effect">${(initEffect >= 0 ? "+" : "") + initEffect}%</span></label>
      </div>
    </div>

    <div class="sim-controls">
      <button class="sim-btn sim-btn-secondary" id="btn-back">← Back</button>
      <button class="sim-btn sim-btn-primary" id="btn-play">Play</button>
      <button class="sim-btn sim-btn-secondary" id="btn-step">Step →</button>
      <button class="sim-btn sim-btn-success" id="btn-new">New Trial</button>
    </div>

    <div class="sim-status" id="status">Press Play to begin</div>

    <div class="sim-charts">
      <div class="sim-chart">
        <div class="sim-chart-title" style="color: #3498db;">Bayesian: P(Treatment > Control)</div>
        <div id="chart-bayes"></div>
      </div>
      <div class="sim-chart">
        <div class="sim-chart-title" style="color: #e74c3c;">Frequentist: p-value</div>
        <div id="chart-freq"></div>
      </div>
    </div>
  `;

  // Helper functions
  function newTrial() {
    pause();
    const sim = new TrialSimulator(params);
    trial = sim.runTrial();
    currentStep = 0;
    render();
  }

  function pause() {
    isPlaying = false;
    container.querySelector("#btn-play").textContent = "Play";
    if (playInterval) clearInterval(playInterval);
  }

  function play() {
    isPlaying = true;
    container.querySelector("#btn-play").textContent = "Pause";
    playInterval = setInterval(() => {
      if (currentStep < trial.steps.length) {
        currentStep++;
        render();
      } else {
        pause();
      }
    }, 150);
  }

  function updateEffect() {
    const t = parseInt(container.querySelector("#param-t").value);
    const c = parseInt(container.querySelector("#param-c").value);
    const effect = t - c;
    container.querySelector("#param-t-val").textContent = t + "%";
    container.querySelector("#param-c-val").textContent = c + "%";
    container.querySelector("#param-effect").textContent = (effect >= 0 ? "+" : "") + effect + "%";
    container.querySelector("#param-effect").style.color = effect > 0 ? "#27ae60" : effect < 0 ? "#e74c3c" : "#666";
    params.pTreatment = t / 100;
    params.pControl = c / 100;
  }

  function render() {
    const steps = trial.steps.slice(0, currentStep);
    const maxN = trial.params.maxN;

    // Status
    const bayesDone = trial.bayesianStopped && currentStep >= trial.bayesianStopped;
    const freqDone = trial.frequentistStopped && currentStep >= trial.frequentistStopped;
    let statusText = `Patient ${currentStep} of ${maxN}`;
    let statusBg = "#ebf5fb";

    if (freqDone) {
      const outcome = trial.frequentistSignificant ? "significant" : "not significant";
      statusText += ` — Final Fisher test: ${outcome}. `;
      statusText += bayesDone ? `Bayesian threshold reached at ${trial.bayesianStopped}.` : "Bayesian threshold never reached.";
    } else if (bayesDone) {
      statusText += ` — Bayesian threshold reached at ${trial.bayesianStopped}. Fisher test planned at ${maxN}.`;
      statusBg = "#e8f8f5";
    } else if (currentStep === 0) {
      statusText = "Press Play or Step to begin the trial";
    }

    container.querySelector("#status").textContent = statusText;
    container.querySelector("#status").style.background = statusBg;

    // Render charts
    renderBayesChart(steps, maxN);
    renderFreqChart(steps, maxN);
  }

  function renderBayesChart(steps, maxN) {
    const chartDiv = container.querySelector("#chart-bayes");
    chartDiv.innerHTML = "";

    const svg = d3.select(chartDiv).append("svg")
      .attr("viewBox", `0 0 ${width} ${height}`);

    const g = svg.append("g");

    const x = d3.scaleLinear().domain([0, maxN]).range([margin.left, width - margin.right]);
    const y = d3.scaleLinear().domain([0, 1]).range([height - margin.bottom, margin.top]);

    // Axes
    g.append("g").attr("transform", `translate(0,${height - margin.bottom})`).call(d3.axisBottom(x).ticks(6));
    g.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d => (d*100)+"%"));

    // Threshold
    g.append("line")
      .attr("x1", margin.left).attr("x2", width - margin.right)
      .attr("y1", y(params.bayesianThreshold)).attr("y2", y(params.bayesianThreshold))
      .attr("stroke", "#27ae60").attr("stroke-dasharray", "5,5").attr("stroke-width", 2);

    // 50% line
    g.append("line")
      .attr("x1", margin.left).attr("x2", width - margin.right)
      .attr("y1", y(0.5)).attr("y2", y(0.5))
      .attr("stroke", "#ddd").attr("stroke-dasharray", "3,3");

    // Data
    if (steps.length > 0) {
      const line = d3.line().x(d => x(d.n)).y(d => y(d.posteriorProb));
      g.append("path").datum(steps).attr("fill", "none").attr("stroke", "#3498db").attr("stroke-width", 2.5).attr("d", line);

      const last = steps[steps.length - 1];
      g.append("circle").attr("cx", x(last.n)).attr("cy", y(last.posteriorProb)).attr("r", 5).attr("fill", "#3498db").attr("stroke", "white");

      if (trial.bayesianStopped && currentStep >= trial.bayesianStopped) {
        g.append("line")
          .attr("x1", x(trial.bayesianStopped)).attr("x2", x(trial.bayesianStopped))
          .attr("y1", margin.top).attr("y2", height - margin.bottom)
          .attr("stroke", "#27ae60").attr("stroke-width", 2).attr("stroke-dasharray", "5,5");
      }
    }
  }

  function renderFreqChart(steps, maxN) {
    const chartDiv = container.querySelector("#chart-freq");
    chartDiv.innerHTML = "";

    const svg = d3.select(chartDiv).append("svg")
      .attr("viewBox", `0 0 ${width} ${height}`);

    const g = svg.append("g");

    const x = d3.scaleLinear().domain([0, maxN]).range([margin.left, width - margin.right]);
    const y = d3.scaleLog().domain([0.001, 1]).range([height - margin.bottom, margin.top]).clamp(true);

    // Axes
    g.append("g").attr("transform", `translate(0,${height - margin.bottom})`).call(d3.axisBottom(x).ticks(6));
    g.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(3).tickFormat(d => d >= 0.01 ? d : ""));

    // Threshold
    g.append("line")
      .attr("x1", margin.left).attr("x2", width - margin.right)
      .attr("y1", y(0.05)).attr("y2", y(0.05))
      .attr("stroke", "#e74c3c").attr("stroke-dasharray", "5,5").attr("stroke-width", 2);

    // Data
    if (steps.length > 0) {
      const line = d3.line().x(d => x(d.n)).y(d => y(Math.max(0.001, d.pValue)));
      g.append("path").datum(steps).attr("fill", "none").attr("stroke", "#e74c3c").attr("stroke-width", 2.5).attr("d", line);

      const last = steps[steps.length - 1];
      g.append("circle").attr("cx", x(last.n)).attr("cy", y(Math.max(0.001, last.pValue))).attr("r", 5).attr("fill", "#e74c3c").attr("stroke", "white");

      if (trial.frequentistStopped && currentStep >= trial.frequentistStopped) {
        g.append("line")
          .attr("x1", x(trial.frequentistStopped)).attr("x2", x(trial.frequentistStopped))
          .attr("y1", margin.top).attr("y2", height - margin.bottom)
          .attr("stroke", "#e74c3c").attr("stroke-width", 2).attr("stroke-dasharray", "5,5");
      }
    }
  }

  // Event handlers
  container.querySelector("#btn-play").onclick = () => isPlaying ? pause() : play();
  container.querySelector("#btn-step").onclick = () => { if (currentStep < trial.steps.length) { currentStep++; render(); } };
  container.querySelector("#btn-back").onclick = () => { if (currentStep > 0) { currentStep--; render(); } };
  container.querySelector("#btn-new").onclick = newTrial;

  container.querySelector("#param-t").oninput = updateEffect;
  container.querySelector("#param-c").oninput = updateEffect;

  container.querySelectorAll(".sim-preset").forEach(btn => {
    btn.onclick = () => {
      container.querySelector("#param-t").value = btn.dataset.t;
      container.querySelector("#param-c").value = btn.dataset.c;
      updateEffect();
      newTrial();
    };
  });

  // Initialize
  newTrial();

  return container;
}

export { TrialSimulator };
