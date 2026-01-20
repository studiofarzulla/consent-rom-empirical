"""Simple policy-gradient agent (REINFORCE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


@dataclass
class PGConfig:
    obs_dim: int
    action_dim: int
    hidden_dim: int = 64
    lr: float = 1e-3
    gamma: float = 0.99


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PolicyGradientAgent:
    def __init__(self, config: PGConfig, seed: int | None = None):
        self.config = config
        self._rng = np.random.default_rng(seed)
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.policy = PolicyNetwork(config.obs_dim, config.action_dim, config.hidden_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.lr)

    def select_action(self, obs: np.ndarray) -> tuple[int, torch.Tensor]:
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits = self.policy(obs_t)
        probs = torch.softmax(logits, dim=1)
        dist = torch.distributions.Categorical(probs=probs)
        action = dist.sample()
        return int(action.item()), dist.log_prob(action)

    def update(self, log_probs: List[torch.Tensor], rewards: List[float]) -> float:
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + self.config.gamma * G
            returns.insert(0, G)
        returns_t = torch.tensor(returns, dtype=torch.float32)
        returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        loss = 0.0
        for log_prob, Gt in zip(log_probs, returns_t):
            loss = loss - log_prob * Gt

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())
