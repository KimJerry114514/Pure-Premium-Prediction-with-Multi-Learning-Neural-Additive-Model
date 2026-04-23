"""NAM baseline model for insurance pure premium prediction.

Architecture per feature sub-network (shape function):
  - Continuous features:  Linear(1→16) → ReLU → Linear(16→16) → ReLU → Linear(16→1)
  - Categorical features: Embedding(num_cats, embed_dim) → Linear(embed_dim→16) → ReLU → Linear(16→16) → ReLU → Linear(16→1)

Output (single-task):
  η = Σ_j f_j(x_j) + bias          (linear predictor)
  μ = exp(η)                        (log-link, ensures positivity)

Two separate models are trained:
  - Frequency task:  Poisson NLL loss, response = ClaimNb, offset = log(Exposure)
  - Severity task:   Gamma   NLL loss, response = Severity (only ClaimNb > 0)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sub-networks (shape functions)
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
# NAM model
# ---------------------------------------------------------------------------

class NAM(nn.Module):
    """Neural Additive Model (single-task, log-link).

    Parameters
    ----------
    num_continuous : int
        Number of continuous feature columns.
    cat_cardinalities : list[int]
        Number of categories for each categorical feature.
    hidden_size : int
        Hidden layer width in each sub-network (default 16).
    embed_dim : int
        Embedding dimension for categorical features (default 4).
    dropout : float
        Dropout rate inside sub-networks.
    """

    def __init__(self, num_continuous: int, cat_cardinalities: list,
                 hidden_size: int = 16, embed_dim: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.num_continuous = num_continuous
        self.cat_cardinalities = cat_cardinalities
        self.num_features = num_continuous + len(cat_cardinalities)

        # Continuous sub-networks
        self.cont_nns = nn.ModuleList([
            ContinuousFeatureNN(hidden_size, dropout)
            for _ in range(num_continuous)
        ])

        # Categorical sub-networks
        self.cat_nns = nn.ModuleList([
            CategoricalFeatureNN(card, embed_dim, hidden_size, dropout)
            for card in cat_cardinalities
        ])

        # Intercept (bias)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor):
        """
        Parameters
        ----------
        x_cont : (batch, num_continuous)  float tensor
        x_cat  : (batch, num_categorical) long  tensor

        Returns
        -------
        eta : (batch,)  linear predictor  Σ f_j(x_j) + bias
        shape_outputs : list of (batch, 1) tensors — per-feature contributions
        """
        shape_outputs = []

        for i, nn_i in enumerate(self.cont_nns):
            shape_outputs.append(nn_i(x_cont[:, i]))

        for i, nn_i in enumerate(self.cat_nns):
            shape_outputs.append(nn_i(x_cat[:, i]))

        # ── 零均值约束: 每个形状函数输出减去 batch 均值 ──
        shape_outputs = [out - out.mean(dim=0) for out in shape_outputs]

        # Stack and sum
        fj = torch.cat(shape_outputs, dim=-1)          # (batch, num_features)
        eta = fj.sum(dim=-1) + self.bias                # (batch,)

        return eta, shape_outputs
