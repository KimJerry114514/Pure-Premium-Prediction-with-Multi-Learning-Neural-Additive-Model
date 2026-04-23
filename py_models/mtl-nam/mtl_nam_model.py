"""MTL-NAM: Multi-Task Learning Neural Additive Model.

Architecture (per the thesis §3.3.1):
  - Shared shape functions f_j(x_j) for all features (identical to NAM baseline):
      Continuous:  1 → 16 → 16 → 1
      Categorical: Emb(C,4) → 4 → 16 → 16 → 1
  - Task-specific weights w_j^(t) per feature per task
  - Task-specific bias β^(t)
  - Linear predictors:
      η_freq = β_freq + Σ_j  w_j^freq  · f_j(x_j)
      η_sev  = β_sev  + Σ_j  w_j^sev   · f_j(x_j)
  - Log-link:  μ = exp(η)
  - Zero-mean constraint on each f_j
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Sub-networks (shape functions) — identical to NAM baseline
# ---------------------------------------------------------------------------

class ContinuousFeatureNN(nn.Module):
    """MLP sub-network for a single continuous feature.  1→16→16→1."""

    def __init__(self, hidden_size: int = 16, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch,) → output: (batch, 1)"""
        return self.net(x.unsqueeze(-1))


class CategoricalFeatureNN(nn.Module):
    """Embedding + MLP sub-network for a single categorical feature."""

    def __init__(self, num_categories: int, embed_dim: int = 4,
                 hidden_size: int = 16, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(num_categories, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch,) long indices → output: (batch, 1)"""
        emb = self.embedding(x.long())
        return self.net(emb)


# ---------------------------------------------------------------------------
# MTL-NAM model
# ---------------------------------------------------------------------------

class MTLNAM(nn.Module):
    """Multi-Task Neural Additive Model (weak-sharing, log-link).

    Shared sub-networks produce shape function outputs f_j(x_j).
    Each task linearly combines them with task-specific weights:
        η^(t) = β^(t) + Σ_j w_j^(t) · f_j(x_j)

    Parameters
    ----------
    num_continuous : int
    cat_cardinalities : list[int]
    hidden_size : int
    embed_dim : int
    dropout : float
    """

    def __init__(self, num_continuous: int, cat_cardinalities: list,
                 hidden_size: int = 16, embed_dim: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.num_continuous = num_continuous
        self.cat_cardinalities = cat_cardinalities
        self.num_features = num_continuous + len(cat_cardinalities)

        # ── Shared sub-networks ──
        self.cont_nns = nn.ModuleList([
            ContinuousFeatureNN(hidden_size, dropout)
            for _ in range(num_continuous)
        ])
        self.cat_nns = nn.ModuleList([
            CategoricalFeatureNN(card, embed_dim, hidden_size, dropout)
            for card in cat_cardinalities
        ])

        # ── Task-specific weights (initialised to 1.0) ──
        self.w_freq = nn.Parameter(torch.ones(self.num_features))
        self.w_sev = nn.Parameter(torch.ones(self.num_features))

        # ── Task-specific biases ──
        self.bias_freq = nn.Parameter(torch.zeros(1))
        self.bias_sev = nn.Parameter(torch.zeros(1))

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor):
        """
        Returns
        -------
        eta_freq : (batch,)  frequency linear predictor
        eta_sev  : (batch,)  severity linear predictor
        shape_outputs : list of (batch, 1) tensors — shared f_j outputs
        """
        shape_outputs = []

        for i, nn_i in enumerate(self.cont_nns):
            shape_outputs.append(nn_i(x_cont[:, i]))

        for i, nn_i in enumerate(self.cat_nns):
            shape_outputs.append(nn_i(x_cat[:, i]))

        # ── Zero-mean constraint ──
        shape_outputs = [out - out.mean(dim=0) for out in shape_outputs]

        # Stack: (batch, num_features)
        fj = torch.cat(shape_outputs, dim=-1)

        # Task-specific weighted sums
        eta_freq = (fj * self.w_freq).sum(dim=-1) + self.bias_freq   # (batch,)
        eta_sev = (fj * self.w_sev).sum(dim=-1) + self.bias_sev     # (batch,)

        return eta_freq, eta_sev, shape_outputs
