// Observable Notebook: Bayesian vs Frequentist Step-Through Simulator
// Copy these cells into an Observable notebook at observablehq.com

// ============================================================================
// CELL 1: Title and Introduction
// ============================================================================
// md`
// # Bayesian vs Frequentist: Step-Through Simulator
//
// Watch how Bayesian and Frequentist methods reach conclusions at different rates
// in a simulated clinical trial. The Bayesian approach can stop early when the
// posterior probability crosses a threshold. Fisher’s exact test determines significance
// once, at the planned final sample size.
//
// **Try it:** Adjust the parameters below and click "New Trial" to see different scenarios.
// `

// ============================================================================
// CELL 2: Interactive Controls (viewof)
// ============================================================================
// viewof params = Inputs.form({
//   pTreatment: Inputs.range([0.1, 0.9], {value: 0.6, step: 0.05, label: "Treatment Success Rate"}),
//   pControl: Inputs.range([0.1, 0.9], {value: 0.4, step: 0.05, label: "Control Success Rate"}),
//   priorStrength: Inputs.range([1, 50], {value: 1, step: 1, label: "Prior Strength"}),
//   bayesianThreshold: Inputs.range([0.8, 0.99], {value: 0.95, step: 0.01, label: "Bayesian Threshold"}),
//   maxN: Inputs.range([20, 150], {value: 80, step: 10, label: "Max Patients per Arm"})
// })

// ============================================================================
// CELL 3: Trial Simulator Class
// ============================================================================
class TrialSimulator {
  constructor(params = {}) {
    this.pTreatment = params.pTreatment ?? 0.6;
    this.pControl = params.pControl ?? 0.4;
    this.maxN = params.maxN ?? 80;
    this.priorAlpha = params.priorStrength ?? 1;
    this.priorBeta = params.priorStrength ?? 1;
    this.bayesianThreshold = params.bayesianThreshold ?? 0.95;
    this.frequentistAlpha = 0.05;
    this.nSamples = 10000;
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
      params: { pTreatment: this.pTreatment, pControl: this.pControl, bayesianThreshold: this.bayesianThreshold, maxN: this.maxN },
      steps,
      bayesianStopped,
      frequentistStopped: this.maxN,
      frequentistSignificant: steps[steps.length - 1].pValue < this.frequentistAlpha
    };
  }
}

// ============================================================================
// CELL 4: Generate Trial (reactive to params)
// ============================================================================
// trial = {
//   trialSeed; // re-run when "New Trial" is pressed
//   mutable currentStep = 0;
//   const sim = new TrialSimulator(params);
//   return sim.runTrial();
// }

// ============================================================================
// CELL 5: Mutable State for Animation
// ============================================================================
// mutable currentStep = 0

// mutable trialSeed = 0

// ============================================================================
// CELL 6: Animation Controls
// ============================================================================
// viewof controls = {
//   const div = html`<div style="display: flex; gap: 10px; margin-bottom: 20px;">
//     <button id="play">Play</button>
//     <button id="step">Step Forward</button>
//     <button id="reset">Reset</button>
//     <button id="newTrial">New Trial</button>
//   </div>`;
//
//   let playing = false;
//   let interval;
//
//   div.querySelector("#play").onclick = () => {
//     playing = !playing;
//     div.querySelector("#play").textContent = playing ? "Pause" : "Play";
//     if (playing) {
//       interval = setInterval(() => {
//         if (mutable currentStep < trial.steps.length) {
//           mutable currentStep++;
//         } else {
//           playing = false;
//           div.querySelector("#play").textContent = "Play";
//           clearInterval(interval);
//         }
//       }, 200);
//     } else {
//       clearInterval(interval);
//     }
//   };
//
//   div.querySelector("#step").onclick = () => {
//     if (mutable currentStep < trial.steps.length) mutable currentStep++;
//   };
//
//   div.querySelector("#reset").onclick = () => { mutable currentStep = 0; };
//
//   div.querySelector("#newTrial").onclick = () => {
//     clearInterval(interval);
//     mutable trialSeed++;
//   };
//
//   invalidation.then(() => clearInterval(interval));
//
//   return div;
// }

// ============================================================================
// CELL 7: Current Data (reactive to currentStep)
// ============================================================================
// currentData = trial.steps.slice(0, currentStep)

// ============================================================================
// CELL 8: Status Display
// ============================================================================
// status = {
//   const bayesDone = trial.bayesianStopped && currentStep >= trial.bayesianStopped;
//   const freqDone = trial.frequentistStopped && currentStep >= trial.frequentistStopped;
//
//   let msg = `Patient ${currentStep} of ${trial.params.maxN || 80}`;
//   if (freqDone) {
//     msg += ` — Final Fisher test: ${trial.frequentistSignificant ? "significant" : "not significant"}.`;
//   }
//   if (bayesDone) msg += ` — Bayesian threshold reached at ${trial.bayesianStopped}.`;
//
//   return html`<div style="padding: 15px; background: ${bayesDone ? '#e8f8f5' : '#ebf5fb'};
//     border-radius: 8px; text-align: center; margin-bottom: 20px;">${msg}</div>`;
// }

// ============================================================================
// CELL 9: Bayesian Chart
// ============================================================================
// bayesianChart = {
//   const width = 500, height = 300;
//   const margin = {top: 20, right: 30, bottom: 40, left: 50};
//
//   const x = d3.scaleLinear()
//     .domain([0, params.maxN])
//     .range([margin.left, width - margin.right]);
//
//   const y = d3.scaleLinear()
//     .domain([0, 1])
//     .range([height - margin.bottom, margin.top]);
//
//   const svg = d3.create("svg").attr("viewBox", [0, 0, width, height]);
//
//   // Axes
//   svg.append("g")
//     .attr("transform", `translate(0,${height - margin.bottom})`)
//     .call(d3.axisBottom(x).ticks(8));
//
//   svg.append("g")
//     .attr("transform", `translate(${margin.left},0)`)
//     .call(d3.axisLeft(y).tickFormat(d => d * 100 + "%"));
//
//   // Threshold line
//   svg.append("line")
//     .attr("x1", margin.left).attr("x2", width - margin.right)
//     .attr("y1", y(params.bayesianThreshold)).attr("y2", y(params.bayesianThreshold))
//     .attr("stroke", "#27ae60").attr("stroke-dasharray", "5,5").attr("stroke-width", 2);
//
//   svg.append("text")
//     .attr("x", width - margin.right - 5).attr("y", y(params.bayesianThreshold) - 5)
//     .attr("text-anchor", "end").attr("font-size", "10px").attr("fill", "#27ae60")
//     .text(`${(params.bayesianThreshold * 100).toFixed(0)}% threshold`);
//
//   // 50% line
//   svg.append("line")
//     .attr("x1", margin.left).attr("x2", width - margin.right)
//     .attr("y1", y(0.5)).attr("y2", y(0.5))
//     .attr("stroke", "#bdc3c7").attr("stroke-dasharray", "3,3");
//
//   // Data line
//   if (currentData.length > 0) {
//     const line = d3.line().x(d => x(d.n)).y(d => y(d.posteriorProb));
//     svg.append("path")
//       .datum(currentData)
//       .attr("fill", "none").attr("stroke", "#3498db").attr("stroke-width", 2.5)
//       .attr("d", line);
//
//     const last = currentData[currentData.length - 1];
//     svg.append("circle")
//       .attr("cx", x(last.n)).attr("cy", y(last.posteriorProb))
//       .attr("r", 5).attr("fill", "#3498db").attr("stroke", "white");
//   }
//
//   // Labels
//   svg.append("text")
//     .attr("x", width / 2).attr("y", height - 5)
//     .attr("text-anchor", "middle").attr("font-size", "12px")
//     .text("Patients per Arm");
//
//   svg.append("text")
//     .attr("transform", "rotate(-90)")
//     .attr("x", -height / 2).attr("y", 15)
//     .attr("text-anchor", "middle").attr("font-size", "12px")
//     .text("P(Treatment > Control)");
//
//   return svg.node();
// }

// ============================================================================
// CELL 10: Frequentist Chart
// ============================================================================
// frequentistChart = {
//   const width = 500, height = 300;
//   const margin = {top: 20, right: 30, bottom: 40, left: 50};
//
//   const x = d3.scaleLinear()
//     .domain([0, params.maxN])
//     .range([margin.left, width - margin.right]);
//
//   const y = d3.scaleLog()
//     .domain([0.001, 1])
//     .range([height - margin.bottom, margin.top])
//     .clamp(true);
//
//   const svg = d3.create("svg").attr("viewBox", [0, 0, width, height]);
//
//   // Axes
//   svg.append("g")
//     .attr("transform", `translate(0,${height - margin.bottom})`)
//     .call(d3.axisBottom(x).ticks(8));
//
//   svg.append("g")
//     .attr("transform", `translate(${margin.left},0)`)
//     .call(d3.axisLeft(y).ticks(4).tickFormat(d => d));
//
//   // Threshold line at 0.05
//   svg.append("line")
//     .attr("x1", margin.left).attr("x2", width - margin.right)
//     .attr("y1", y(0.05)).attr("y2", y(0.05))
//     .attr("stroke", "#e74c3c").attr("stroke-dasharray", "5,5").attr("stroke-width", 2);
//
//   svg.append("text")
//     .attr("x", width - margin.right - 5).attr("y", y(0.05) - 5)
//     .attr("text-anchor", "end").attr("font-size", "10px").attr("fill", "#e74c3c")
//     .text("p = 0.05");
//
//   // Data line
//   if (currentData.length > 0) {
//     const line = d3.line().x(d => x(d.n)).y(d => y(Math.max(0.001, d.pValue)));
//     svg.append("path")
//       .datum(currentData)
//       .attr("fill", "none").attr("stroke", "#e74c3c").attr("stroke-width", 2.5)
//       .attr("d", line);
//
//     const last = currentData[currentData.length - 1];
//     svg.append("circle")
//       .attr("cx", x(last.n)).attr("cy", y(Math.max(0.001, last.pValue)))
//       .attr("r", 5).attr("fill", "#e74c3c").attr("stroke", "white");
//   }
//
//   // Labels
//   svg.append("text")
//     .attr("x", width / 2).attr("y", height - 5)
//     .attr("text-anchor", "middle").attr("font-size", "12px")
//     .text("Patients per Arm");
//
//   svg.append("text")
//     .attr("transform", "rotate(-90)")
//     .attr("x", -height / 2).attr("y", 15)
//     .attr("text-anchor", "middle").attr("font-size", "12px")
//     .text("p-value (log scale)");
//
//   return svg.node();
// }

// ============================================================================
// CELL 11: Side-by-side Layout
// ============================================================================
// html`<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
//   <div>
//     <h3 style="margin: 0 0 10px 0; color: #3498db;">Bayesian: P(Treatment > Control)</h3>
//     ${bayesianChart}
//   </div>
//   <div>
//     <h3 style="margin: 0 0 10px 0; color: #e74c3c;">Frequentist: p-value</h3>
//     ${frequentistChart}
//   </div>
// </div>`

// ============================================================================
// CELL 12: Key Insight
// ============================================================================
// insight = {
//   if (currentStep === 0) return md`*Press Play or Step Forward to begin the trial.*`;
//
//   const last = currentData[currentData.length - 1];
//   const bayesDone = trial.bayesianStopped && currentStep >= trial.bayesianStopped;
//   const freqDone = trial.frequentistStopped && currentStep >= trial.frequentistStopped;
//
//   if (bayesDone && !freqDone) {
//     return md`The Bayesian rule stopped at ${trial.bayesianStopped} patients per arm.
//     The fixed-sample test waits until ${trial.frequentistStopped} per arm.`;
//   }
//   if (freqDone) {
//     return md`Final Fisher p-value: ${last.pValue.toFixed(3)} (${trial.frequentistSignificant ? "significant" : "not significant"}).`;
//   }
//
//   return md`**Current:** Posterior probability = ${(last.posteriorProb * 100).toFixed(1)}%, p-value = ${last.pValue.toFixed(3)}`;
// }

export { TrialSimulator };
