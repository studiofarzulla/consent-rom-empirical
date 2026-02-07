#!/usr/bin/env python3
"""Run friction form ablation study on existing results.

This script can run ablations on previously-generated results without
re-running the full simulation. Addresses reviewer Issue #1/#6.

Usage:
    python run_ablation.py --results-dir ./results/rom
    python run_ablation.py --results-dir ./results/iql_quick
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from consent_rom.experiments.sweep import run_ablation_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run friction form ablation on existing results"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        required=True,
        help="Directory containing metrics.csv from previous run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)

    # Look for metrics.csv in analysis subdir or root
    metrics_path = results_dir / "analysis" / "metrics.csv"
    if not metrics_path.exists():
        metrics_path = results_dir / "metrics.csv"

    if not metrics_path.exists():
        print(f"Error: Could not find metrics.csv in {results_dir}")
        print("Expected at: {results_dir}/analysis/metrics.csv")
        return

    print(f"Loading metrics from: {metrics_path}")
    metrics_df = pd.read_csv(metrics_path)

    print(f"Found {len(metrics_df)} conditions")
    print(f"Alpha range: [{metrics_df['alpha'].min():.2f}, {metrics_df['alpha'].max():.2f}]")
    print(f"Sigma range: [{metrics_df['sigma'].min():.2f}, {metrics_df['sigma'].max():.2f}]")
    print(f"Epsilon range: [{metrics_df['epsilon'].min():.2f}, {metrics_df['epsilon'].max():.2f}]")

    # Run ablation analysis
    ablation_df = run_ablation_analysis(metrics_df, results_dir)

    print(f"\nAblation results saved to: {results_dir}/analysis/friction_ablation.csv")
    print(f"LaTeX table saved to: {results_dir}/analysis/friction_ablation_table.tex")


if __name__ == "__main__":
    main()
