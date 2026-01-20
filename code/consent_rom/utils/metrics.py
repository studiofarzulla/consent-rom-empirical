"""Metrics for AoC + ROM experiments."""

from __future__ import annotations

from typing import List

import numpy as np


def compute_reward_gap(mean_reward: float, optimal_reward: float = 0.0) -> float:
    return optimal_reward - mean_reward


def compute_convergence_time(policy_history: List[np.ndarray], delta: float = 1e-3) -> int:
    for idx in range(1, len(policy_history)):
        diff = np.linalg.norm(policy_history[idx] - policy_history[idx - 1])
        if diff < delta:
            return idx
    return len(policy_history)


def compute_policy_variance(policy_vectors: List[np.ndarray]) -> float:
    if len(policy_vectors) == 0:
        return 0.0
    stacked = np.stack(policy_vectors, axis=0)
    mean_vec = np.mean(stacked, axis=0)
    diffs = stacked - mean_vec
    return float(np.mean(np.sum(diffs ** 2, axis=1)))


def pareto_frontier(points: np.ndarray) -> np.ndarray:
    frontier = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            if np.all(q >= p) and np.any(q > p):
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    return np.array(frontier)


def compute_pareto_inefficiency(reward_vectors: np.ndarray) -> np.ndarray:
    if reward_vectors.size == 0:
        return np.array([])
    frontier = pareto_frontier(reward_vectors)
    distances = []
    for r in reward_vectors:
        dists = np.linalg.norm(frontier - r[None, :], axis=1)
        distances.append(float(np.min(dists)))
    return np.array(distances)


def compute_gini(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    sorted_vals = np.sort(values)
    n = len(values)
    cumulative = np.cumsum(sorted_vals)
    gini = (n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n
    return float(gini)


def consent_violation_rate(violations: np.ndarray) -> float:
    if violations.size == 0:
        return 0.0
    return float(np.mean(violations))


def shock_recovery_time(series: List[float], threshold: float) -> int:
    for idx, value in enumerate(series):
        if value >= threshold:
            return idx
    return len(series)
