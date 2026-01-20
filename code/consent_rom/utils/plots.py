"""Plotting utilities for the unified study."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_style("whitegrid")


def plot_heatmaps(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric in ["reward_gap", "convergence_time", "policy_variance", "pareto_inefficiency"]:
        pivot = metrics_df.pivot_table(index="alpha", columns="sigma", values=metric, aggfunc="mean")
        plt.figure(figsize=(8, 6))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis")
        plt.title(f"{metric} across alpha x sigma")
        plt.tight_layout()
        plt.savefig(output_dir / f"heatmap_{metric}_alpha_sigma.png")
        plt.close()

        pivot = metrics_df.pivot_table(index="alpha", columns="epsilon", values=metric, aggfunc="mean")
        plt.figure(figsize=(8, 6))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="magma")
        plt.title(f"{metric} across alpha x epsilon")
        plt.tight_layout()
        plt.savefig(output_dir / f"heatmap_{metric}_alpha_epsilon.png")
        plt.close()


def plot_learning_curve(episode_df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    curve = episode_df.groupby("episode")["mean_reward"].mean().reset_index()
    plt.figure(figsize=(8, 5))
    plt.plot(curve["episode"], curve["mean_reward"], color="steelblue")
    plt.title("Average learning curve")
    plt.xlabel("Episode")
    plt.ylabel("Mean reward")
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve_mean_reward.png")
    plt.close()
