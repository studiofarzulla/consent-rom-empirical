"""Baseline agents for comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class GreedyConfig:
    action_map: np.ndarray


class RandomAgent:
    def __init__(self, action_dim: int, seed: int | None = None):
        self.action_dim = action_dim
        self._rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray) -> int:
        return int(self._rng.integers(0, self.action_dim))


class GreedyAgent:
    """Greedy agent chooses action that best matches target given weights."""

    def __init__(self, config: GreedyConfig, weights: np.ndarray, targets: np.ndarray):
        self.config = config
        self.weights = weights
        self.targets = targets

    def select_action(self, obs: np.ndarray) -> int:
        best_action = 0
        best_score = -np.inf
        for idx, action in enumerate(self.config.action_map):
            next_state = obs + action
            diff = next_state - self.targets
            utility = -np.sum(self.weights * (diff ** 2))
            if utility > best_score:
                best_score = utility
                best_action = idx
        return best_action


class CentralizedPlanner:
    """Centralized planner chooses joint action to maximize total utility."""

    def __init__(self, action_map: np.ndarray, weights: np.ndarray, targets: np.ndarray):
        self.action_map = action_map
        self.weights = weights
        self.targets = targets

    def select_joint_action(self, obs: np.ndarray) -> List[int]:
        n_agents, action_dim = self.weights.shape[0], self.action_map.shape[0]
        best_actions = [0 for _ in range(n_agents)]
        best_score = -np.inf

        for a0 in range(action_dim):
            joint = [a0]
            for _ in range(1, n_agents):
                joint.append(a0)
            deltas = np.sum(self.action_map[joint], axis=0)
            next_state = obs + deltas
            diff = next_state[None, :] - self.targets
            utility = -np.sum(self.weights * (diff ** 2))
            if utility > best_score:
                best_score = utility
                best_actions = joint
        return best_actions
