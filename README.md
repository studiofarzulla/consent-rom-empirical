# consent-rom-empirical

Empirical validation codebase for the **Axiom of Consent** (AoC) friction framework and the **Replicator-Optimisation Mechanism** (ROM).

## Overview

This codebase tests two key claims:

1. **Friction predicts coordination failure**: The friction function F = σ(1+ε)/(1+α) captures how stakes (σ), entropy (ε), and alignment (α) combine to predict when multi-agent systems fail to coordinate.

2. **ROM matches RL performance**: Replicator dynamics (ROM) achieve comparable coordination outcomes to reinforcement learning (IQL) with simpler analytical machinery.

## Key Results

| Metric | ROM | IQL | p-value |
|--------|-----|-----|---------|
| Mean consent violation rate | 0.750 | 0.772 | 0.70 (n.s.) |
| Stakes→violations correlation | r=0.74 | r=0.84 | both p<0.0001 |

**Finding**: Stakes (σ) is the dominant driver of consent violations. Alignment and entropy contribute but are secondary.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick ROM run (27 configs, ~20 hours)
python run_study.py --config configs/rom_fast.json --output-dir ./results/rom

# Quick IQL run (27 configs, ~20 hours)
python run_study.py --config configs/iql_quick.json --output-dir ./results/iql_quick
```

## Configuration

Key config parameters:
- `n_agents`: Number of agents (default: 4)
- `n_resources`: Number of resources to allocate (default: 3)
- `n_replications`: Replications per condition (default: 2-5)
- `n_episodes`: Training episodes per replication (default: 100-500)
- `agent`: `iql` (Independent Q-Learning), `pg` (Policy Gradient), `greedy`, `random`
- `use_rom`: `true` for ROM dynamics, `false` for RL baseline
- `sweep`: Parameter grid for α, σ, ε

## Output Structure

```
results/
├── rom/
│   ├── raw/           # Per-episode data
│   └── analysis/
│       └── metrics.csv  # Aggregated metrics per condition
└── iql_quick/
    └── analysis/
        └── metrics.csv
```

## Metrics

- `friction`: F = σ(1+ε)/(1+α)
- `consent_violation_rate`: Proportion of episodes with utility below min_utility threshold
- `reward_gap`: Difference between max and min agent rewards
- `convergence_time`: Episodes to reach stable policy
- `pareto_inefficiency`: Distance from Pareto frontier
- `gini`: Reward inequality across agents

## Citation

If you use this codebase, please cite:

```
Farzulla, M. (2025). consent-rom-empirical: Empirical validation of the Axiom of Consent
friction framework and Replicator-Optimisation Mechanism. GitHub repository.
```

## Related Papers

- **Axiom of Consent**: Friction-based framework for understanding coordination failure
- **ROM**: Replicator-Optimisation Mechanism for multi-agent dynamics

## License

MIT
