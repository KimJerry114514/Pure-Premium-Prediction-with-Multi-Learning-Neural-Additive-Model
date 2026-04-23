"""Loss functions and evaluation metrics for NAM.

Frequency task : Poisson NLL  (with exposure offset)
Severity task  : Gamma   NLL
General        : RMSE, MAE
"""

import torch
import torch.nn.functional as F


# ── Loss functions ──────────────────────────────────────────────────────────

def poisson_nll(eta: torch.Tensor, claim_nb: torch.Tensor,
                exposure: torch.Tensor) -> torch.Tensor:
    """Poisson negative log-likelihood.

    η  = linear predictor from NAM (log-scale)
    μ  = exp(η) * exposure
    NLL = mean( μ - y * log(μ) )    (ignoring constant log(y!) term)
    """
    log_mu = eta + torch.log(exposure.clamp(min=1e-8))
    mu = torch.exp(log_mu)
    nll = mu - claim_nb * log_mu
    return nll.mean()


def gamma_nll(eta: torch.Tensor, severity: torch.Tensor) -> torch.Tensor:
    """Gamma deviance loss (unit deviance / 2).

    η = linear predictor (log-scale)
    μ = exp(η)
    Deviance_i = 2 * [ y/μ - log(y/μ) - 1 ]
    We minimise mean deviance which is equivalent to Gamma MLE.
    """
    mu = torch.exp(eta).clamp(min=1e-8)
    ratio = severity / mu
    deviance = 2.0 * (ratio - torch.log(ratio.clamp(min=1e-8)) - 1.0)
    return deviance.mean()


def output_penalty(shape_outputs: list) -> torch.Tensor:
    """L2 penalty on each sub-network's output (output regularisation)."""
    norms = [out.pow(2).mean() for out in shape_outputs]
    return sum(norms) / len(norms)


def l2_penalty(model: torch.nn.Module) -> torch.Tensor:
    """L2 weight decay on all model parameters."""
    return sum(p.pow(2).sum() for p in model.parameters())


# ── Evaluation metrics ──────────────────────────────────────────────────────

@torch.no_grad()
def compute_metrics_freq(eta: torch.Tensor, claim_nb: torch.Tensor,
                         exposure: torch.Tensor) -> dict:
    """Compute frequency-task metrics on Poisson scale."""
    log_mu = eta + torch.log(exposure.clamp(min=1e-8))
    mu = torch.exp(log_mu)

    # Poisson NLL
    nll = (mu - claim_nb * log_mu).mean().item()

    # Predict annualised frequency for RMSE/MAE
    freq_true = claim_nb / exposure.clamp(min=1e-8)
    freq_pred = torch.exp(eta)

    rmse = torch.sqrt(F.mse_loss(freq_pred, freq_true)).item()
    mae = (freq_pred - freq_true).abs().mean().item()

    return {"nll": nll, "rmse": rmse, "mae": mae}


@torch.no_grad()
def compute_metrics_sev(eta: torch.Tensor,
                        severity: torch.Tensor) -> dict:
    """Compute severity-task metrics on Gamma scale."""
    mu = torch.exp(eta).clamp(min=1e-8)

    # Gamma deviance (= 2 * NLL up to constant)
    ratio = severity / mu
    nll = (2.0 * (ratio - torch.log(ratio.clamp(min=1e-8)) - 1.0)).mean().item()

    rmse = torch.sqrt(F.mse_loss(mu, severity)).item()
    mae = (mu - severity).abs().mean().item()

    return {"nll": nll, "rmse": rmse, "mae": mae}
