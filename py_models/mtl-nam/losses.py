"""Loss functions and evaluation metrics for MTL-NAM.

Frequency task : Poisson NLL  (with exposure offset)
Severity task  : Gamma   NLL  (masked to policies with claims only)
Joint loss     : α · L_freq + (1-α) · L_sev
"""

import torch
import torch.nn.functional as F


# ── Loss functions ──────────────────────────────────────────────────────────

def poisson_nll(eta: torch.Tensor, claim_nb: torch.Tensor,
                exposure: torch.Tensor) -> torch.Tensor:
    """Poisson NLL. η = log-scale predictor, μ = exp(η) * exposure."""
    log_mu = eta + torch.log(exposure.clamp(min=1e-8))
    mu = torch.exp(log_mu)
    nll = mu - claim_nb * log_mu
    return nll.mean()


def gamma_nll_masked(eta: torch.Tensor, severity: torch.Tensor,
                     has_claim: torch.Tensor) -> torch.Tensor:
    """Gamma deviance loss, masked to policies with claims only.

    Returns 0 if no claims in batch (avoids NaN).
    """
    mask = has_claim.bool()
    if mask.sum() == 0:
        return torch.tensor(0.0, device=eta.device, requires_grad=True)

    eta_c = eta[mask]
    sev_c = severity[mask]
    mu = torch.exp(eta_c).clamp(min=1e-8)
    ratio = sev_c / mu
    deviance = 2.0 * (ratio - torch.log(ratio.clamp(min=1e-8)) - 1.0)
    return deviance.mean()


def joint_loss(eta_freq, eta_sev, claim_nb, exposure, severity, has_claim,
               alpha: float = 0.5) -> tuple:
    """Weighted multi-task loss: α · L_freq + (1-α) · L_sev."""
    l_freq = poisson_nll(eta_freq, claim_nb, exposure)
    l_sev = gamma_nll_masked(eta_sev, severity, has_claim)
    total = alpha * l_freq + (1.0 - alpha) * l_sev
    return total, l_freq, l_sev


def output_penalty(shape_outputs: list) -> torch.Tensor:
    """L2 penalty on each sub-network's output."""
    norms = [out.pow(2).mean() for out in shape_outputs]
    return sum(norms) / len(norms)


def l2_penalty(model: torch.nn.Module) -> torch.Tensor:
    """L2 weight decay on all model parameters."""
    return sum(p.pow(2).sum() for p in model.parameters())


# ── Evaluation metrics ──────────────────────────────────────────────────────

@torch.no_grad()
def compute_metrics_freq(eta: torch.Tensor, claim_nb: torch.Tensor,
                         exposure: torch.Tensor) -> dict:
    log_mu = eta + torch.log(exposure.clamp(min=1e-8))
    mu = torch.exp(log_mu)
    nll = (mu - claim_nb * log_mu).mean().item()
    freq_true = claim_nb / exposure.clamp(min=1e-8)
    freq_pred = torch.exp(eta)
    rmse = torch.sqrt(F.mse_loss(freq_pred, freq_true)).item()
    mae = (freq_pred - freq_true).abs().mean().item()
    return {"nll": nll, "rmse": rmse, "mae": mae}


@torch.no_grad()
def compute_metrics_sev(eta: torch.Tensor, severity: torch.Tensor,
                        has_claim: torch.Tensor) -> dict:
    """Severity metrics computed only on policies with claims."""
    mask = has_claim.bool()
    if mask.sum() == 0:
        return {"nll": 0.0, "rmse": 0.0, "mae": 0.0}

    eta_c = eta[mask]
    sev_c = severity[mask]
    mu = torch.exp(eta_c).clamp(min=1e-8)
    ratio = sev_c / mu
    nll = (2.0 * (ratio - torch.log(ratio.clamp(min=1e-8)) - 1.0)).mean().item()
    rmse = torch.sqrt(F.mse_loss(mu, sev_c)).item()
    mae = (mu - sev_c).abs().mean().item()
    return {"nll": nll, "rmse": rmse, "mae": mae}
