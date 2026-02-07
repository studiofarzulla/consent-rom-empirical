"""Alternative friction functional forms for ablation study.

Compares canonical form F = σ(1+ε)/(1+α) against alternatives
to validate the theoretical specification from ROM paper.

Reviewer Issue #1/#6: "IQL comparison (p=0.70) validates nothing.
Need ablations on functional form."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy import stats


# --- Friction Functional Forms ---

def friction_canonical(sigma: float, epsilon: float, alpha: float) -> float:
    """Canonical form from ROM paper: F = σ(1+ε)/(1+α).

    Theoretical justification: Stakes amplified by information asymmetry,
    dampened by alignment. Multiplicative structure reflects interaction
    effects (misalignment + asymmetry compound non-additively).
    """
    return sigma * (1.0 + epsilon) / (1.0 + alpha)


def friction_linear(sigma: float, epsilon: float, alpha: float) -> float:
    """Linear additive form: F = σ + ε - α.

    Null hypothesis: Effects are separable and additive.
    If this performs as well as canonical, multiplicative structure
    is not empirically justified.
    """
    return sigma + epsilon - alpha


def friction_multiplicative_alt(sigma: float, epsilon: float, alpha: float) -> float:
    """Alternative multiplicative: F = σ·ε/(1+α).

    Stakes scale directly with asymmetry (no baseline).
    Tests whether the (1+ε) baseline term is necessary.
    """
    return sigma * epsilon / (1.0 + alpha)


def friction_threshold(sigma: float, epsilon: float, alpha: float, threshold: float = 0.1) -> float:
    """Threshold form: F = max(0, canonical - threshold).

    Tests whether friction has a "dead zone" where small values
    don't produce observable effects.
    """
    return max(0.0, friction_canonical(sigma, epsilon, alpha) - threshold)


def friction_quadratic(sigma: float, epsilon: float, alpha: float) -> float:
    """Quadratic interaction: F = σ(1+ε²)/(1+α²).

    Tests whether squared terms better capture nonlinear effects.
    """
    return sigma * (1.0 + epsilon ** 2) / (1.0 + alpha ** 2)


def friction_logistic(sigma: float, epsilon: float, alpha: float, k: float = 5.0) -> float:
    """Logistic saturation: F = σ / (1 + exp(-k(ε-α))).

    Tests whether friction saturates rather than scaling linearly.
    Bounded between 0 and σ.
    """
    return sigma / (1.0 + np.exp(-k * (epsilon - alpha)))


# --- Registry of all forms for ablation ---

FRICTION_FORMS: Dict[str, Callable[[float, float, float], float]] = {
    "canonical": friction_canonical,
    "linear": friction_linear,
    "multiplicative_alt": friction_multiplicative_alt,
    "threshold": friction_threshold,
    "quadratic": friction_quadratic,
    "logistic": friction_logistic,
}


def compute_all_frictions(sigma: float, epsilon: float, alpha: float) -> Dict[str, float]:
    """Compute friction values for all functional forms."""
    return {name: fn(sigma, epsilon, alpha) for name, fn in FRICTION_FORMS.items()}


# --- Statistical comparison utilities ---

@dataclass
class AblationResult:
    """Results for a single friction form ablation."""
    form_name: str
    r_squared: float
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float
    rmse: float
    mae: float
    aic: float
    bic: float
    n_obs: int


def compute_ablation_stats(
    friction_values: np.ndarray,
    target_values: np.ndarray,
    form_name: str,
    n_params: int = 2,  # intercept + slope
) -> AblationResult:
    """Compute comparison statistics for a friction form via linear regression.

    Runs OLS regression: consent_violation_rate ~ friction
    This properly measures how well friction predicts CVR on a common scale.

    Args:
        friction_values: Friction values (predictor X)
        target_values: Observed consent violation rates (response Y)
        form_name: Name of the friction form
        n_params: Number of parameters in regression (intercept + slope)

    Returns:
        AblationResult with R², correlations, AIC/BIC, etc.
    """
    n = len(friction_values)

    # Correlations
    pearson_r, pearson_p = stats.pearsonr(friction_values, target_values)
    spearman_rho, spearman_p = stats.spearmanr(friction_values, target_values)

    # Linear regression: Y = β₀ + β₁X + ε
    # R² from regression is correlation squared (for simple linear regression)
    r_squared = pearson_r ** 2

    # Compute fitted values and residuals for AIC/BIC
    slope, intercept, _, _, _ = stats.linregress(friction_values, target_values)
    predicted = intercept + slope * friction_values
    residuals = target_values - predicted

    # RMSE and MAE from regression
    ss_res = np.sum(residuals ** 2)
    rmse = np.sqrt(ss_res / n)
    mae = np.mean(np.abs(residuals))

    # AIC and BIC (assuming Gaussian errors)
    # For linear regression: log-likelihood ∝ -n/2 * log(RSS/n)
    if ss_res > 0 and n > n_params:
        sigma_sq = ss_res / n  # MLE estimate
        log_likelihood = -n / 2 * np.log(2 * np.pi * sigma_sq) - n / 2
        aic = 2 * n_params - 2 * log_likelihood
        bic = n_params * np.log(n) - 2 * log_likelihood
    else:
        aic = np.inf
        bic = np.inf

    return AblationResult(
        form_name=form_name,
        r_squared=r_squared,
        pearson_r=pearson_r,
        pearson_p=pearson_p,
        spearman_rho=spearman_rho,
        spearman_p=spearman_p,
        rmse=rmse,
        mae=mae,
        aic=aic,
        bic=bic,
        n_obs=n,
    )


def run_friction_ablation(
    sigma_values: np.ndarray,
    epsilon_values: np.ndarray,
    alpha_values: np.ndarray,
    target_values: np.ndarray,
) -> List[AblationResult]:
    """Run full ablation study across all friction forms.

    Regression-based comparison: For each friction form, runs
    CVR ~ F via OLS and computes R², correlations, AIC/BIC.

    Args:
        sigma_values: Array of sigma (stakes) values per condition
        epsilon_values: Array of epsilon (asymmetry) values per condition
        alpha_values: Array of alpha (alignment) values per condition
        target_values: Observed consent violation rates per condition

    Returns:
        List of AblationResult, one per friction form, sorted by R²
    """
    results = []

    for form_name, fn in FRICTION_FORMS.items():
        friction_values = np.array([
            fn(s, e, a) for s, e, a in zip(sigma_values, epsilon_values, alpha_values)
        ])

        # No normalization needed - regression handles scale differences
        result = compute_ablation_stats(
            friction_values,
            target_values,
            form_name,
        )
        results.append(result)

    # Sort by R² descending
    results.sort(key=lambda x: x.r_squared, reverse=True)
    return results


def format_ablation_table(results: List[AblationResult]) -> str:
    """Format ablation results as a LaTeX table for the paper."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Friction Form Ablation Study}",
        r"\label{tab:friction_ablation}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Form & $R^2$ & $r$ & $\rho$ & RMSE & AIC & BIC \\",
        r"\midrule",
    ]

    for r in results:
        sig_r = "***" if r.pearson_p < 0.001 else "**" if r.pearson_p < 0.01 else "*" if r.pearson_p < 0.05 else ""
        sig_rho = "***" if r.spearman_p < 0.001 else "**" if r.spearman_p < 0.01 else "*" if r.spearman_p < 0.05 else ""

        lines.append(
            f"{r.form_name.replace('_', ' ').title()} & "
            f"{r.r_squared:.3f} & "
            f"{r.pearson_r:.3f}{sig_r} & "
            f"{r.spearman_rho:.3f}{sig_rho} & "
            f"{r.rmse:.4f} & "
            f"{r.aic:.1f} & "
            f"{r.bic:.1f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}",
        r"\small",
        r"\item Note: $r$ = Pearson correlation, $\rho$ = Spearman correlation.",
        r"\item * $p < 0.05$, ** $p < 0.01$, *** $p < 0.001$.",
        r"\item AIC/BIC lower is better.",
        r"\end{tablenotes}",
        r"\end{table}",
    ])

    return "\n".join(lines)
