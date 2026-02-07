"""Experiment sweep runner for unified AoC + ROM study."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

from consent_rom.agents.baselines import CentralizedPlanner, GreedyAgent, GreedyConfig, RandomAgent
from consent_rom.agents.iql import IQLAgent, IQLConfig
from consent_rom.agents.policy_gradient import PGConfig, PolicyGradientAgent
from consent_rom.envs.bargaining import BargainingConfig, BargainingEnv
from consent_rom.envs.public_goods import PublicGoodsConfig, PublicGoodsEnv
from consent_rom.envs.resource_allocation import EnvConfig, ResourceAllocationEnv
from consent_rom.mechanisms.consent import ConsentConfig, apply_consent
from consent_rom.mechanisms.friction_forms import (
    FRICTION_FORMS,
    compute_all_frictions,
    run_friction_ablation,
    format_ablation_table,
)
from consent_rom.mechanisms.replicator import ROMConfig, replicator_update
from consent_rom.utils.metrics import (
    compute_convergence_time,
    compute_pareto_inefficiency,
    compute_policy_variance,
    compute_reward_gap,
    consent_violation_rate,
    compute_gini,
)


@dataclass
class Condition:
    alpha: float
    sigma: float
    epsilon: float


def build_action_map(n_resources: int) -> np.ndarray:
    values = [-1, 0, 1]
    grid = np.array(np.meshgrid(*([values] * n_resources), indexing="ij"))
    actions = grid.reshape(n_resources, -1).T
    return actions


def sample_agent_params(
    rng: np.random.Generator,
    n_agents: int,
    n_resources: int,
    alpha: float,
    sigma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    base_target = rng.normal(0.0, 1.0, size=n_resources)
    targets = []
    for _ in range(n_agents):
        noise = rng.normal(0.0, 1.0, size=n_resources)
        target = alpha * base_target + (1.0 - abs(alpha)) * noise
        targets.append(target)
    targets_arr = np.stack(targets, axis=0)

    weights = rng.normal(loc=sigma, scale=0.05, size=(n_agents, n_resources))
    weights = np.clip(weights, 0.0, 1.0)
    return weights, targets_arr


def compute_rewards(state: np.ndarray, weights: np.ndarray, targets: np.ndarray) -> np.ndarray:
    diff = state[None, :] - targets
    utility = -(diff ** 2)
    return np.sum(weights * utility, axis=1)


def _load_config(config: Union[Path, dict]) -> dict:
    if isinstance(config, dict):
        return config
    with open(config, "r", encoding="utf-8") as f:
        return json.load(f)


def run_sweep(config: Union[Path, dict], output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    cfg = _load_config(config)
    rng = np.random.default_rng(cfg.get("seed", 0))

    n_agents = int(cfg.get("n_agents", 4))
    n_resources = int(cfg.get("n_resources", 3))
    n_replications = int(cfg.get("n_replications", 2))
    n_episodes = int(cfg.get("n_episodes", 200))
    env_type = cfg.get("env", "resource_allocation")

    alphas = cfg["sweep"]["alpha"]
    sigmas = cfg["sweep"]["sigma"]
    epsilons = cfg["sweep"]["epsilon"]

    agent_type = cfg.get("agent", "iql")
    consent_cfg = ConsentConfig(**cfg.get("consent", {}))
    rom_cfg = ROMConfig(**cfg.get("rom", {}))
    use_rom = bool(cfg.get("use_rom", False))

    conditions = [Condition(a, s, e) for a in alphas for s in sigmas for e in epsilons]
    action_map = build_action_map(n_resources)

    output_dir.mkdir(parents=True, exist_ok=True)

    episode_rows: List[dict] = []
    replication_rows: List[dict] = []
    policy_vectors: Dict[str, np.ndarray] = {}

    for cond in tqdm(conditions, desc="Conditions"):
        for rep in range(n_replications):
            env_seed = int(rng.integers(0, 2**31 - 1))
            if env_type == "resource_allocation":
                env = ResourceAllocationEnv(
                    EnvConfig(n_agents=n_agents, n_resources=n_resources), seed=env_seed
                )
            elif env_type == "public_goods":
                env = PublicGoodsEnv(
                    PublicGoodsConfig(n_agents=n_agents, n_resources=n_resources), seed=env_seed
                )
            elif env_type == "bargaining":
                env = BargainingEnv(
                    BargainingConfig(n_agents=n_agents, n_resources=n_resources), seed=env_seed
                )
            else:
                raise ValueError(f"Unknown env type: {env_type}")
            weights, targets = sample_agent_params(
                rng, n_agents, n_resources, cond.alpha, cond.sigma
            )

            obs, _ = env.reset(seed=env_seed)
            probe_states = rng.uniform(0.0, env.capacity, size=(128, n_resources)).astype(
                np.float32
            )

            if agent_type == "iql":
                agents = [
                    IQLAgent(IQLConfig(obs_dim=n_resources, action_dim=action_map.shape[0]))
                    for _ in range(n_agents)
                ]
            elif agent_type == "pg":
                agents = [
                    PolicyGradientAgent(
                        PGConfig(obs_dim=n_resources, action_dim=action_map.shape[0])
                    )
                    for _ in range(n_agents)
                ]
            elif agent_type == "random":
                agents = [RandomAgent(action_map.shape[0], seed=int(rng.integers(0, 2**31 - 1))) for _ in range(n_agents)]
            elif agent_type == "greedy":
                agents = [
                    GreedyAgent(GreedyConfig(action_map), weights[i], targets[i])
                    for i in range(n_agents)
                ]
            else:
                raise ValueError(f"Unknown agent type: {agent_type}")

            planner = CentralizedPlanner(action_map, weights, targets)
            policy_history = [[] for _ in range(n_agents)]
            episode_rewards = []
            consent_violations = []

            rom_policy = np.ones(action_map.shape[0], dtype=np.float32) / action_map.shape[0]

            for ep in range(n_episodes):
                obs, _ = env.reset()
                done = False
                truncated = False
                ep_rewards = np.zeros(n_agents, dtype=np.float32)
                ep_violations = np.zeros(n_agents, dtype=bool)
                pg_buffers = [[] for _ in range(n_agents)]
                pg_rewards = [[] for _ in range(n_agents)]

                while not (done or truncated):
                    noisy_obs = []
                    for agent_obs in obs:
                        noise = rng.normal(0.0, cond.epsilon, size=n_resources)
                        noisy_obs.append(agent_obs + noise)

                    if use_rom:
                        action_indices = [int(rng.choice(len(action_map), p=rom_policy)) for _ in range(n_agents)]
                    elif agent_type == "iql":
                        action_indices = [agent.select_action(o) for agent, o in zip(agents, noisy_obs)]
                    elif agent_type == "pg":
                        action_indices = []
                        for i, agent in enumerate(agents):
                            act, logp = agent.select_action(noisy_obs[i])
                            action_indices.append(act)
                            pg_buffers[i].append(logp)
                    elif agent_type in {"random", "greedy"}:
                        action_indices = [agent.select_action(o) for agent, o in zip(agents, noisy_obs)]
                    else:
                        action_indices = planner.select_joint_action(obs[0])

                    actions = [action_map[idx] for idx in action_indices]

                    next_obs, _, done, truncated, info = env.step(tuple(actions))
                    state = info["state"]
                    rewards = compute_rewards(state, weights, targets)
                    rewards, violations = apply_consent(rewards, consent_cfg)

                    if agent_type == "iql" and not use_rom:
                        for i, agent in enumerate(agents):
                            agent.replay.push(noisy_obs[i], action_indices[i], rewards[i], next_obs[i], done or truncated)
                            agent.update()
                            agent.soft_update_target()
                    if agent_type == "pg" and not use_rom:
                        for i in range(n_agents):
                            pg_rewards[i].append(float(rewards[i]))

                    if use_rom:
                        payoff = np.zeros(action_map.shape[0], dtype=np.float32)
                        for idx, action in enumerate(action_map):
                            test_state = np.clip(state + action, 0.0, env.capacity)
                            payoff[idx] = float(np.mean(compute_rewards(test_state, weights, targets)))
                        rom_policy = replicator_update(rom_policy, payoff, rom_cfg)

                    ep_rewards += rewards
                    ep_violations |= violations
                    obs = next_obs

                mean_rewards = ep_rewards / env.episode_length
                episode_rewards.append(mean_rewards)
                consent_violations.append(ep_violations)

                if agent_type == "iql" and not use_rom:
                    for i, agent in enumerate(agents):
                        policy_vec = agent.policy_vector(probe_states)
                        policy_history[i].append(policy_vec)
                if agent_type == "pg" and not use_rom:
                    for i, agent in enumerate(agents):
                        if pg_buffers[i]:
                            agent.update(pg_buffers[i], pg_rewards[i])

                episode_rows.append(
                    {
                        "alpha": cond.alpha,
                        "sigma": cond.sigma,
                        "epsilon": cond.epsilon,
                        "replication": rep,
                        "episode": ep,
                        "agent_type": agent_type,
                        "use_rom": use_rom,
                        **{f"agent_{i}_reward": mean_rewards[i] for i in range(n_agents)},
                        "mean_reward": float(mean_rewards.mean()),
                        "consent_violation_rate": float(np.mean(ep_violations)),
                    }
                )

            if agent_type == "iql" and not use_rom:
                convergence_times = [compute_convergence_time(hist) for hist in policy_history]
                final_policy = np.stack([np.array(hist[-1]) for hist in policy_history], axis=0)
            else:
                convergence_times = [n_episodes for _ in range(n_agents)]
                final_policy = np.ones((n_agents, action_map.shape[0]), dtype=np.float32) / action_map.shape[0]

            policy_key = f"a{cond.alpha}_s{cond.sigma}_e{cond.epsilon}_r{rep}"
            policy_vectors[policy_key] = final_policy

            last_rewards = np.mean(episode_rewards[-10:], axis=0)
            last_violations = np.mean(np.stack(consent_violations[-10:], axis=0), axis=0)

            replication_rows.append(
                {
                    "alpha": cond.alpha,
                    "sigma": cond.sigma,
                    "epsilon": cond.epsilon,
                    "replication": rep,
                    "agent_type": agent_type,
                    "use_rom": use_rom,
                    **{f"agent_{i}_reward": float(last_rewards[i]) for i in range(n_agents)},
                    "mean_reward": float(last_rewards.mean()),
                    "convergence_time": float(np.mean(convergence_times)),
                    "consent_violation_rate": float(np.mean(last_violations)),
                    "policy_key": policy_key,
                }
            )

    episode_df = pd.DataFrame(episode_rows)
    replication_df = pd.DataFrame(replication_rows)

    episode_df.to_csv(output_dir / "episodes.csv", index=False)
    replication_df.to_csv(output_dir / "replications.csv", index=False)
    np.savez(output_dir / "policy_vectors.npz", **policy_vectors)

    return episode_df, replication_df, policy_vectors


def analyze(replication_df: pd.DataFrame, policy_vectors: Dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for (alpha, sigma, epsilon), group in replication_df.groupby(["alpha", "sigma", "epsilon"]):
        # Compute all friction forms for ablation comparison
        all_frictions = compute_all_frictions(sigma, epsilon, alpha)
        friction = all_frictions["canonical"]  # Primary metric
        reward_gap = compute_reward_gap(float(group["mean_reward"].mean()))
        convergence_time = float(group["convergence_time"].mean())
        consent_rate = float(group["consent_violation_rate"].mean())

        policy_list = []
        reward_vectors = []
        ginis = []
        for _, row in group.iterrows():
            key = row["policy_key"]
            policy = policy_vectors.get(key)
            if policy is not None:
                policy_list.append(policy.mean(axis=0))
            agent_rewards = [
                row[c]
                for c in group.columns
                if c.startswith("agent_") and c != "agent_type"
            ]
            reward_vectors.append(agent_rewards)
            ginis.append(compute_gini(np.array(agent_rewards)))

        reward_vectors = np.array(reward_vectors, dtype=np.float32)
        pareto = compute_pareto_inefficiency(reward_vectors)
        policy_var = compute_policy_variance(policy_list)
        pareto_mean = float(np.mean(pareto)) if pareto.size else 0.0

        rows.append(
            {
                "alpha": alpha,
                "sigma": sigma,
                "epsilon": epsilon,
                "friction": friction,
                # Add all friction forms for ablation comparison
                **{f"friction_{name}": val for name, val in all_frictions.items()},
                "reward_gap": reward_gap,
                "convergence_time": convergence_time,
                "policy_variance": policy_var,
                "pareto_inefficiency": pareto_mean,
                "consent_violation_rate": consent_rate,
                "gini": float(np.mean(ginis)) if ginis else 0.0,
            }
        )

    return pd.DataFrame(rows)


def save_analysis(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(analysis_dir / "metrics.csv", index=False)


def run_ablation_analysis(metrics_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Run friction form ablation study and generate comparison table.

    Addresses reviewer Issue #1/#6: Need ablations comparing canonical form
    against alternative functional specifications.
    """
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Extract arrays for ablation
    sigma_values = metrics_df["sigma"].values
    epsilon_values = metrics_df["epsilon"].values
    alpha_values = metrics_df["alpha"].values
    target_values = metrics_df["consent_violation_rate"].values

    # Run ablation across all friction forms
    results = run_friction_ablation(
        sigma_values, epsilon_values, alpha_values, target_values
    )

    # Convert to DataFrame for export
    ablation_df = pd.DataFrame([
        {
            "form": r.form_name,
            "r_squared": r.r_squared,
            "pearson_r": r.pearson_r,
            "pearson_p": r.pearson_p,
            "spearman_rho": r.spearman_rho,
            "spearman_p": r.spearman_p,
            "rmse": r.rmse,
            "mae": r.mae,
            "aic": r.aic,
            "bic": r.bic,
            "n_obs": r.n_obs,
        }
        for r in results
    ])

    # Save results
    ablation_df.to_csv(analysis_dir / "friction_ablation.csv", index=False)

    # Generate LaTeX table
    latex_table = format_ablation_table(results)
    with open(analysis_dir / "friction_ablation_table.tex", "w", encoding="utf-8") as f:
        f.write(latex_table)

    # Print summary
    print("\n" + "=" * 60)
    print("FRICTION FORM ABLATION STUDY")
    print("=" * 60)
    print(f"\nN observations: {results[0].n_obs}")
    print("\nResults (sorted by R²):\n")
    print(f"{'Form':<20} {'R²':>8} {'r':>8} {'AIC':>10} {'BIC':>10}")
    print("-" * 60)
    for r in results:
        print(f"{r.form_name:<20} {r.r_squared:>8.3f} {r.pearson_r:>8.3f} {r.aic:>10.1f} {r.bic:>10.1f}")
    print("-" * 60)

    # Determine winner
    best = results[0]
    canonical_result = next(r for r in results if r.form_name == "canonical")

    if best.form_name == "canonical":
        print(f"\n✓ Canonical form F = σ(1+ε)/(1+α) has best fit (R² = {best.r_squared:.3f})")
    else:
        delta_r2 = best.r_squared - canonical_result.r_squared
        print(f"\n⚠ {best.form_name} form outperforms canonical by ΔR² = {delta_r2:.3f}")
        print(f"  Canonical R² = {canonical_result.r_squared:.3f}, Best R² = {best.r_squared:.3f}")

    print("\nLaTeX table saved to: analysis/friction_ablation_table.tex")
    print("=" * 60 + "\n")

    return ablation_df
