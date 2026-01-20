"""Consent-preserving mechanisms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ConsentConfig:
    min_utility: float = -1.0
    penalty: float = 0.0


def apply_consent(
    rewards: np.ndarray, config: ConsentConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply consent constraint/penalty and return adjusted rewards and violations."""
    violations = rewards < config.min_utility
    adjusted = rewards.copy()
    if config.penalty > 0.0:
        adjusted[violations] -= config.penalty
    return adjusted, violations
