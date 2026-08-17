#!/usr/bin/env python3
"""Compare accent-steering results across tau values."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_score(csv_path):
    """Return UK target score, US target score, and their balanced mean."""
    scores = {}
    with csv_path.open(newline="") as file:
        for row in csv.DictReader(file):
            source = row["source"]
            target = row["target"]
            us_probability = float(row["intervention_us_mean"])

            if (source, target) == ("US", "UK"):
                scores["US_to_UK"] = 1.0 - us_probability
            elif (source, target) == ("UK", "US"):
                scores["UK_to_US"] = us_probability

    if len(scores) != 2:
        raise ValueError(f"Missing US->UK or UK->US result in {csv_path}")

    balanced = (scores["US_to_UK"] + scores["UK_to_US"]) / 2.0
    return scores["US_to_UK"], scores["UK_to_US"], balanced


def main():
    parser = argparse.ArgumentParser(
        description="Rank tau using balanced bidirectional accent steering."
    )
    parser.add_argument(
        "experiment_dir",
        nargs="?",
        type=Path,
        default=Path("old_exp/voxprofile_accent/mimi_nlatent5120_k51"),
        help="Directory containing reconstruct_audio_accent_<tau> folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tau_steering_curve.png"),
        help="Output plot path (default: tau_steering_curve.png).",
    )
    args = parser.parse_args()

    results = []
    pattern = "reconstruct_audio_accent_*/accent_classification/alpha_*/mean_accent.csv"
    for csv_path in args.experiment_dir.glob(pattern):
        tau = float(csv_path.parents[2].name.rsplit("_", 1)[1])
        alpha = float(csv_path.parent.name.split("_", 1)[1])
        us_to_uk, uk_to_us, balanced = read_score(csv_path)
        results.append((tau, alpha, us_to_uk, uk_to_us, balanced))

    if not results:
        raise SystemExit(f"No mean_accent.csv files found under {args.experiment_dir}")

    scores_by_tau = defaultdict(list)
    for tau, _, _, _, balanced in results:
        scores_by_tau[tau].append(balanced)

    ranking = sorted(
        ((sum(scores) / len(scores), tau) for tau, scores in scores_by_tau.items()),
        reverse=True,
    )
    best = max(results, key=lambda result: result[-1])

    print("Tau ranking (mean balanced score across alpha)")
    print("tau\tscore")
    for score, tau in ranking:
        print(f"{tau:g}\t{score:.6f}")

    tau, alpha, us_to_uk, uk_to_us, balanced = best
    print("\nBest single operating point")
    print("tau\talpha\tUS->UK\tUK->US\tbalanced")
    print(f"{tau:g}\t{alpha:g}\t{us_to_uk:.6f}\t{uk_to_us:.6f}\t{balanced:.6f}")

    curves = defaultdict(list)
    for tau, alpha, _, _, balanced in results:
        curves[tau].append((alpha, balanced))

    plt.figure(figsize=(8, 5))
    for tau in sorted(curves):
        points = sorted(curves[tau])
        alphas = [point[0] for point in points]
        scores = [point[1] for point in points]
        plt.plot(alphas, scores, marker="o", label=f"tau={tau:g}")

    plt.xscale("log")
    plt.xlabel("Steering strength (alpha)")
    plt.ylabel("Balanced target-accent score")
    plt.title("Accent steering across tau")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=200)
    plt.close()
    print(f"\nSaved plot to {args.output}")


if __name__ == "__main__":
    main()
