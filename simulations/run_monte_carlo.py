"""
Monte Carlo simulation runner for Bayesian vs Frequentist comparison.

Generates data for the Observable Monte Carlo Dashboard visualization.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path

from trial_simulator import TrialParams, run_monte_carlo, summarize_monte_carlo


def run_scenario(
    p_treatment: float,
    p_control: float,
    n_trials: int = 1000,
    max_n: int = 100,
    seed: int = 42,
) -> dict:
    """Run Monte Carlo simulation for a single scenario."""
    params = TrialParams(
        p_treatment=p_treatment,
        p_control=p_control,
        max_n_per_arm=max_n,
        seed=seed,
    )

    print(f"Running {n_trials} trials: p_treatment={p_treatment}, p_control={p_control}...")
    results = run_monte_carlo(params, n_trials=n_trials, seed=seed)
    summary = summarize_monte_carlo(results)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Monte Carlo simulations")
    parser.add_argument("--n-trials", type=int, default=1000, help="Number of trials per scenario")
    parser.add_argument("--max-n", type=int, default=100, help="Max patients per arm")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--output-dir", type=str, default="simulations/output", help="Output directory")
    parser.add_argument("--quick", action="store_true", help="Run fewer trials for quick testing")

    args = parser.parse_args()

    n_trials = 100 if args.quick else args.n_trials
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define scenarios to test
    scenarios = [
        # Null effects (for Type I error estimation)
        {"p_treatment": 0.5, "p_control": 0.5, "label": "null_50"},
        {"p_treatment": 0.3, "p_control": 0.3, "label": "null_30"},
        {"p_treatment": 0.7, "p_control": 0.7, "label": "null_70"},

        # Small effects
        {"p_treatment": 0.55, "p_control": 0.45, "label": "small_effect_10"},
        {"p_treatment": 0.50, "p_control": 0.40, "label": "small_effect_10b"},

        # Moderate effects
        {"p_treatment": 0.60, "p_control": 0.40, "label": "moderate_effect_20"},
        {"p_treatment": 0.55, "p_control": 0.35, "label": "moderate_effect_20b"},

        # Large effects
        {"p_treatment": 0.70, "p_control": 0.30, "label": "large_effect_40"},
        {"p_treatment": 0.80, "p_control": 0.40, "label": "large_effect_40b"},

        # Very large effects
        {"p_treatment": 0.90, "p_control": 0.50, "label": "very_large_effect_40"},
    ]

    all_summaries = []

    for scenario in scenarios:
        summary = run_scenario(
            p_treatment=scenario["p_treatment"],
            p_control=scenario["p_control"],
            n_trials=n_trials,
            max_n=args.max_n,
            seed=args.seed,
        )
        summary["label"] = scenario["label"]
        all_summaries.append(summary)

        # Print quick summary
        print(f"  Bayesian mean stop: {summary['bayesian_mean_stop']:.1f}")
        print(f"  Frequentist mean stop: {summary['frequentist_mean_stop']:.1f}")
        print(f"  Bayesian positive rate: {summary['bayesian_positive_rate']:.3f}")
        print(f"  Frequentist positive rate: {summary['frequentist_positive_rate']:.3f}")
        print()

    # Save combined results
    output_file = output_dir / "monte_carlo_summary.json"

    # Convert numpy types for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(item) for item in obj]
        elif hasattr(obj, 'item'):  # numpy scalar
            return obj.item()
        return obj

    with open(output_file, "w") as f:
        json.dump(convert_for_json(all_summaries), f, indent=2)

    print(f"Results saved to {output_file}")

    # Also save a simplified version for the dashboard (without full stopping time arrays)
    simplified = []
    for s in all_summaries:
        simplified.append({
            "label": s["label"],
            "true_effect": s["true_effect"],
            "p_treatment": s["p_treatment"],
            "p_control": s["p_control"],
            "is_null_scenario": s["is_null_scenario"],
            "n_trials": s["n_trials"],
            "bayesian_mean_stop": s["bayesian_mean_stop"],
            "bayesian_median_stop": s["bayesian_median_stop"],
            "frequentist_mean_stop": s["frequentist_mean_stop"],
            "frequentist_median_stop": s["frequentist_median_stop"],
            "bayesian_positive_rate": s["bayesian_positive_rate"],
            "frequentist_positive_rate": s["frequentist_positive_rate"],
            "bayesian_conclusions": s["bayesian_conclusions"],
            "frequentist_conclusions": s["frequentist_conclusions"],
        })

    simplified_file = output_dir / "monte_carlo_dashboard.json"
    with open(simplified_file, "w") as f:
        json.dump(simplified, f, indent=2)

    print(f"Dashboard data saved to {simplified_file}")


if __name__ == "__main__":
    main()
