"""CLI entry point for unified AoC + ROM empirical study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from consent_rom.experiments.sweep import analyze, run_sweep, save_analysis, run_ablation_analysis
from consent_rom.utils.plots import plot_heatmaps, plot_learning_curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified AoC + ROM study")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./results")
    return parser.parse_args()


def _deep_merge(base: Dict, override: Dict) -> Dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    cfg = _load_config(Path(args.config))

    if "runs" in cfg:
        base = {k: v for k, v in cfg.items() if k != "runs"}
        for run_cfg in cfg["runs"]:
            merged = _deep_merge(base, run_cfg)
            name = run_cfg.get("name", f"{merged.get('env')}_{merged.get('agent')}")
            run_output = output_dir / name
            episode_df, replication_df, policy_vectors = run_sweep(merged, run_output)
            metrics_df = analyze(replication_df, policy_vectors)
            save_analysis(metrics_df, run_output)
            plot_heatmaps(metrics_df, run_output / "analysis")
            plot_learning_curve(episode_df, run_output / "analysis")
            # Run friction form ablation study
            run_ablation_analysis(metrics_df, run_output)
    else:
        episode_df, replication_df, policy_vectors = run_sweep(cfg, output_dir)
        metrics_df = analyze(replication_df, policy_vectors)
        save_analysis(metrics_df, output_dir)
        plot_heatmaps(metrics_df, output_dir / "analysis")
        plot_learning_curve(episode_df, output_dir / "analysis")
        # Run friction form ablation study
        run_ablation_analysis(metrics_df, output_dir)


if __name__ == "__main__":
    main()
