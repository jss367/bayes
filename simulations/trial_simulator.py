"""
Clinical Trial Simulator: Bayesian vs Frequentist Convergence

Simulates two-arm clinical trials with binary outcomes, tracking both
Bayesian posterior probabilities and frequentist p-values at each step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Literal
import numpy as np
from scipy import stats


@dataclass
class TrialParams:
    """Parameters for a simulated clinical trial."""
    p_treatment: float = 0.6  # True success probability for treatment
    p_control: float = 0.4    # True success probability for control
    max_n_per_arm: int = 100  # Maximum patients per arm
    prior_alpha: float = 1.0  # Beta prior alpha (for both arms)
    prior_beta: float = 1.0   # Beta prior beta (for both arms)
    bayesian_threshold: float = 0.95  # Posterior prob to declare winner
    frequentist_alpha: float = 0.05   # Significance level
    n_posterior_samples: int = 10000  # Samples for posterior comparison
    seed: int | None = None   # Random seed for reproducibility

    @property
    def true_effect(self) -> float:
        """True difference in success probabilities."""
        return self.p_treatment - self.p_control


@dataclass
class PatientStep:
    """State of the trial after adding one patient to each arm."""
    n: int  # Patients per arm so far
    treatment_successes: int
    treatment_failures: int
    control_successes: int
    control_failures: int
    posterior_prob_treatment_better: float
    p_value: float

    # Posterior distribution parameters (for visualization)
    treatment_posterior_alpha: float
    treatment_posterior_beta: float
    control_posterior_alpha: float
    control_posterior_beta: float


@dataclass
class TrialResult:
    """Complete result of a simulated trial."""
    params: TrialParams
    steps: list[PatientStep] = field(default_factory=list)

    # The Bayesian rule may stop early. The fixed-sample test ends at its planned size.
    bayesian_stopped_at: int | None = None
    frequentist_stopped_at: int | None = None

    # Conclusions
    bayesian_conclusion: Literal["treatment_better", "control_better", "inconclusive"] = "inconclusive"
    frequentist_conclusion: Literal["significant", "not_significant"] = "not_significant"

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "true_effect": self.params.true_effect,
            "p_treatment": self.params.p_treatment,
            "p_control": self.params.p_control,
            "prior": {
                "alpha": self.params.prior_alpha,
                "beta": self.params.prior_beta
            },
            "bayesian_threshold": self.params.bayesian_threshold,
            "frequentist_alpha": self.params.frequentist_alpha,
            "max_n_per_arm": self.params.max_n_per_arm,
            "steps": [asdict(step) for step in self.steps],
            "bayesian_stopped_at": self.bayesian_stopped_at,
            "frequentist_stopped_at": self.frequentist_stopped_at,
            "bayesian_conclusion": self.bayesian_conclusion,
            "frequentist_conclusion": self.frequentist_conclusion,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


class TrialSimulator:
    """Simulates a two-arm clinical trial comparing Bayesian and Frequentist approaches."""

    def __init__(self, params: TrialParams | None = None):
        self.params = params or TrialParams()
        self.rng = np.random.default_rng(self.params.seed)

    def compute_posterior_prob_treatment_better(
        self,
        treatment_alpha: float,
        treatment_beta: float,
        control_alpha: float,
        control_beta: float,
    ) -> float:
        """
        Compute P(p_treatment > p_control) via Monte Carlo sampling.

        Uses the posterior Beta distributions for each arm.
        """
        treatment_samples = self.rng.beta(treatment_alpha, treatment_beta, self.params.n_posterior_samples)
        control_samples = self.rng.beta(control_alpha, control_beta, self.params.n_posterior_samples)
        return float(np.mean(treatment_samples > control_samples))

    def compute_p_value(
        self,
        treatment_successes: int,
        treatment_failures: int,
        control_successes: int,
        control_failures: int,
    ) -> float:
        """
        Compute two-sided p-value using Fisher's exact test.

        Tests null hypothesis that treatment and control have same success rate.
        """
        contingency_table = [
            [treatment_successes, treatment_failures],
            [control_successes, control_failures],
        ]
        _, p_value = stats.fisher_exact(contingency_table)
        return float(p_value)

    def run_trial(self) -> TrialResult:
        """
        Run a complete trial simulation.

        Adds one patient to each arm at each step, tracking both Bayesian
        and Frequentist metrics until max_n or stopping conditions are met.
        """
        result = TrialResult(params=self.params)

        # Running counts
        treatment_successes = 0
        treatment_failures = 0
        control_successes = 0
        control_failures = 0

        # Track if we've already stopped (for recording purposes)
        bayesian_stopped = False

        for n in range(1, self.params.max_n_per_arm + 1):
            # Simulate one patient in each arm
            treatment_outcome = self.rng.random() < self.params.p_treatment
            control_outcome = self.rng.random() < self.params.p_control

            if treatment_outcome:
                treatment_successes += 1
            else:
                treatment_failures += 1

            if control_outcome:
                control_successes += 1
            else:
                control_failures += 1

            # Compute posterior parameters
            treatment_alpha = self.params.prior_alpha + treatment_successes
            treatment_beta = self.params.prior_beta + treatment_failures
            control_alpha = self.params.prior_alpha + control_successes
            control_beta = self.params.prior_beta + control_failures

            # Compute Bayesian posterior probability
            posterior_prob = self.compute_posterior_prob_treatment_better(
                treatment_alpha, treatment_beta,
                control_alpha, control_beta
            )

            # Compute frequentist p-value
            p_value = self.compute_p_value(
                treatment_successes, treatment_failures,
                control_successes, control_failures
            )

            # Record step
            step = PatientStep(
                n=n,
                treatment_successes=treatment_successes,
                treatment_failures=treatment_failures,
                control_successes=control_successes,
                control_failures=control_failures,
                posterior_prob_treatment_better=posterior_prob,
                p_value=p_value,
                treatment_posterior_alpha=treatment_alpha,
                treatment_posterior_beta=treatment_beta,
                control_posterior_alpha=control_alpha,
                control_posterior_beta=control_beta,
            )
            result.steps.append(step)

            # Check Bayesian stopping condition
            if not bayesian_stopped:
                if posterior_prob >= self.params.bayesian_threshold:
                    result.bayesian_stopped_at = n
                    result.bayesian_conclusion = "treatment_better"
                    bayesian_stopped = True
                elif posterior_prob <= (1 - self.params.bayesian_threshold):
                    result.bayesian_stopped_at = n
                    result.bayesian_conclusion = "control_better"
                    bayesian_stopped = True

        # Interim p-values are for the trajectory. Only the final test decides the outcome.
        if result.steps:
            final_step = result.steps[-1]
            result.frequentist_stopped_at = final_step.n
            if final_step.p_value < self.params.frequentist_alpha:
                result.frequentist_conclusion = "significant"

        return result


def run_monte_carlo(
    params: TrialParams,
    n_trials: int = 1000,
    seed: int | None = None,
) -> list[TrialResult]:
    """
    Run multiple trials for Monte Carlo analysis.

    Returns a list of TrialResult objects for aggregation.
    """
    results = []
    base_seed = seed if seed is not None else np.random.default_rng().integers(0, 2**31)

    for i in range(n_trials):
        trial_params = TrialParams(
            p_treatment=params.p_treatment,
            p_control=params.p_control,
            max_n_per_arm=params.max_n_per_arm,
            prior_alpha=params.prior_alpha,
            prior_beta=params.prior_beta,
            bayesian_threshold=params.bayesian_threshold,
            frequentist_alpha=params.frequentist_alpha,
            n_posterior_samples=params.n_posterior_samples,
            seed=base_seed + i,
        )
        sim = TrialSimulator(trial_params)
        results.append(sim.run_trial())

    return results


def summarize_monte_carlo(results: list[TrialResult]) -> dict:
    """
    Summarize Monte Carlo results for visualization.

    Returns aggregate statistics about stopping times, conclusions, etc.
    """
    n_trials = len(results)

    # Extract stopping times (None becomes max_n for analysis)
    max_n = results[0].params.max_n_per_arm
    bayesian_stop_times = [
        r.bayesian_stopped_at if r.bayesian_stopped_at else max_n
        for r in results
    ]
    frequentist_stop_times = [
        r.frequentist_stopped_at if r.frequentist_stopped_at else max_n
        for r in results
    ]

    # Count conclusions
    bayesian_treatment_better = sum(1 for r in results if r.bayesian_conclusion == "treatment_better")
    bayesian_control_better = sum(1 for r in results if r.bayesian_conclusion == "control_better")
    bayesian_inconclusive = sum(1 for r in results if r.bayesian_conclusion == "inconclusive")

    frequentist_significant = sum(1 for r in results if r.frequentist_conclusion == "significant")
    frequentist_not_significant = sum(1 for r in results if r.frequentist_conclusion == "not_significant")

    # Determine if this was a null scenario (no true effect)
    true_effect = results[0].params.true_effect
    is_null = abs(true_effect) < 0.001

    return {
        "n_trials": n_trials,
        "true_effect": true_effect,
        "p_treatment": results[0].params.p_treatment,
        "p_control": results[0].params.p_control,
        "is_null_scenario": is_null,

        "bayesian_stopping_times": bayesian_stop_times,
        "bayesian_mean_stop": float(np.mean(bayesian_stop_times)),
        "bayesian_median_stop": float(np.median(bayesian_stop_times)),

        "frequentist_stopping_times": frequentist_stop_times,
        "frequentist_mean_stop": float(np.mean(frequentist_stop_times)),
        "frequentist_median_stop": float(np.median(frequentist_stop_times)),

        "bayesian_conclusions": {
            "treatment_better": bayesian_treatment_better,
            "control_better": bayesian_control_better,
            "inconclusive": bayesian_inconclusive,
        },
        "frequentist_conclusions": {
            "significant": frequentist_significant,
            "not_significant": frequentist_not_significant,
        },

        # Error rates (interpretation depends on whether null is true)
        "bayesian_positive_rate": (bayesian_treatment_better + bayesian_control_better) / n_trials,
        "frequentist_positive_rate": frequentist_significant / n_trials,
    }


# Command-line interface
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run clinical trial simulations")
    parser.add_argument("--p-treatment", type=float, default=0.6, help="Treatment success probability")
    parser.add_argument("--p-control", type=float, default=0.4, help="Control success probability")
    parser.add_argument("--max-n", type=int, default=100, help="Max patients per arm")
    parser.add_argument("--threshold", type=float, default=0.95, help="Bayesian stopping threshold")
    parser.add_argument("--alpha", type=float, default=0.05, help="Frequentist significance level")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")

    args = parser.parse_args()

    params = TrialParams(
        p_treatment=args.p_treatment,
        p_control=args.p_control,
        max_n_per_arm=args.max_n,
        bayesian_threshold=args.threshold,
        frequentist_alpha=args.alpha,
        seed=args.seed,
    )

    sim = TrialSimulator(params)
    result = sim.run_trial()

    output = result.to_json()

    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"Results written to {args.output}")
    else:
        print(output)
