"""Replicator-optimisation mechanism (ROM) updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ROMConfig:
    lr: float = 0.1
    temperature: float = 1.0


def replicator_update(policy: np.ndarray, payoff: np.ndarray, config: ROMConfig) -> np.ndarray:
    """Apply a replicator update on a policy distribution given payoffs."""
    if policy.ndim != 1:
        raise ValueError("Policy must be a 1D distribution")
    payoff_scaled = payoff / max(config.temperature, 1e-6)
    avg_payoff = float(np.dot(policy, payoff_scaled))
    new_policy = policy * np.exp(config.lr * (payoff_scaled - avg_payoff))
    new_policy = np.clip(new_policy, 1e-8, None)
    new_policy /= np.sum(new_policy)
    return new_policy
