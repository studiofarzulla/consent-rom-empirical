# Unified AoC + ROM Empirical Plan

## Objectives
- Empirically validate the friction function with coordination failure proxies.
- Evaluate consent-preserving constraints under noise and misalignment.
- Compare ROM dynamics vs RL baselines on stability and recoverability.

## Experimental Tracks
1) Friction validation
- Factorial sweep: alignment (alpha), stakes (sigma), entropy (epsilon)
- Environments: resource allocation (core), public goods (follow-up)
- Outcomes: reward gap, convergence time, policy variance, Pareto inefficiency

2) Axiom of Consent tests
- Consent constraints: minimum acceptable utility per agent
- Consent penalties: add penalty for violations, compare to unconstrained
- Outcomes: consent-violation rate, welfare loss, fairness (Gini/inequality)

3) ROM vs RL stability
- ROM: replicator update on policy distribution
- RL: IQL and greedy baselines
- Outcomes: convergence stability, shock recovery time, oscillation magnitude

## Empirical Deliverables
- Plots: heatmaps, learning curves, stability curves, regression diagnostics
- Regression models: friction vs additive vs multiplicative vs independent effects
- Tables: model comparison (AIC/BIC), consent vs efficiency trade-offs

## Implementation Plan (Fast Wins)
1) Build a small experiment harness with JSON config support
2) Implement baseline agents (random, greedy, centralized)
3) Implement consent mechanism (constraints + penalty)
4) Implement ROM dynamics (replicator update)
5) Add metrics + plots and ship a small example config

## Extensions
- Additional environments (public goods, bargaining)
- More agent types (policy gradient)
- Counterfactual tests: remove friction terms, quantify effect sizes
