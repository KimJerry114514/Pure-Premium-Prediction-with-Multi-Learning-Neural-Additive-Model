"""Hyperparameter configuration for MTL-NAM training.

Usage:
    from importlib import import_module
    config_mod = import_module("py_models.mtl-nam.config")
    cfg = config_mod.MTLNAMConfig()
"""

from dataclasses import dataclass, asdict
import json, os


@dataclass
class MTLNAMConfig:
    # ── data ────────────────────────────────────────────────────────────────
    data_path: str = "data/processed/freMTPL2_prepared.csv"
    output_dir: str = "py_models/outputs_mtl-nam"

    # ── architecture ────────────────────────────────────────────────────────
    hidden_size: int = 16           # hidden units per sub-network layer
    embed_dim: int = 4              # embedding dimension for categorical features
    dropout: float = 0.0            # dropout rate in sub-networks

    # ── training ────────────────────────────────────────────────────────────
    num_epochs: int = 100
    batch_size: int = 2048
    lr: float = 0.001
    lr_decay: float = 0.995         # StepLR gamma per epoch
    patience: int = 10              # early stopping, 0 = disabled

    # ── multi-task ──────────────────────────────────────────────────────────
    alpha: float = 0.8              # loss weight: alpha * L_freq + (1-alpha) * L_sev

    # ── regularisation ──────────────────────────────────────────────────────
    output_reg: float = 0.0         # L2 penalty on sub-network outputs
    l2_reg: float = 0.0             # L2 weight decay on all parameters

    # ── device ──────────────────────────────────────────────────────────────
    device: str = "cuda"            # "auto" | "cpu" | "cuda"

    # ── helpers ─────────────────────────────────────────────────────────────
    def to_dict(self):
        return asdict(self)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "MTLNAMConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
