"""Dataset & data utilities for MTL-NAM training on freMTPL2.

Reuses the same feature encoding as the NAM baseline.
Adds a JointDataset that returns both frequency and severity targets
for multi-task joint training.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ── Feature definitions (identical to NAM baseline) ─────────────────────────
CONTINUOUS_FEATURES = ["BonusMalus", "Density"]
CATEGORICAL_FEATURES = ["Area", "VehPower", "VehBrand", "Region", "VehGas", "VehAge", "DrivAge"]


# ── Encoders ────────────────────────────────────────────────────────────────

class FeatureEncoder:
    """Fit on training data; transform train / val / test consistently."""

    def __init__(self, continuous_cols: list, categorical_cols: list):
        self.continuous_cols = continuous_cols
        self.categorical_cols = categorical_cols
        self.cont_mean = None
        self.cont_std = None
        self.cat_maps: dict = {}
        self.cat_cardinalities: list = []

    def fit(self, df: pd.DataFrame):
        self.cont_mean = df[self.continuous_cols].mean().values.astype(np.float32)
        self.cont_std = df[self.continuous_cols].std().values.astype(np.float32)
        self.cont_std[self.cont_std < 1e-8] = 1.0

        self.cat_maps = {}
        self.cat_cardinalities = []
        for col in self.categorical_cols:
            unique_vals = sorted(df[col].unique())
            mapping = {v: i for i, v in enumerate(unique_vals)}
            self.cat_maps[col] = mapping
            self.cat_cardinalities.append(len(mapping))
        return self

    def transform_continuous(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.continuous_cols].values.astype(np.float32)
        return (arr - self.cont_mean) / self.cont_std

    def transform_categorical(self, df: pd.DataFrame) -> np.ndarray:
        result = np.zeros((len(df), len(self.categorical_cols)), dtype=np.int64)
        for j, col in enumerate(self.categorical_cols):
            mapping = self.cat_maps[col]
            max_idx = len(mapping)
            result[:, j] = df[col].map(lambda v, m=mapping, mx=max_idx: m.get(v, mx)).values
        return result


# ── Torch Dataset for MTL joint training ────────────────────────────────────

class JointDataset(Dataset):
    """All policies. Returns features + freq targets + sev targets.

    For policies with no claims (ClaimNb == 0), severity is set to 0
    and has_claim mask is False so the severity loss can be masked.
    """

    def __init__(self, x_cont: np.ndarray, x_cat: np.ndarray,
                 claim_nb: np.ndarray, exposure: np.ndarray,
                 severity: np.ndarray, has_claim: np.ndarray):
        self.x_cont = torch.from_numpy(x_cont).float()
        self.x_cat = torch.from_numpy(x_cat).long()
        self.claim_nb = torch.from_numpy(claim_nb.astype(np.float32))
        self.exposure = torch.from_numpy(exposure.astype(np.float32))
        self.severity = torch.from_numpy(severity.astype(np.float32))
        self.has_claim = torch.from_numpy(has_claim.astype(np.bool_))

    def __len__(self):
        return len(self.claim_nb)

    def __getitem__(self, idx):
        return (self.x_cont[idx], self.x_cat[idx],
                self.claim_nb[idx], self.exposure[idx],
                self.severity[idx], self.has_claim[idx])


# ── Data loading helpers ────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def build_fold_datasets(df: pd.DataFrame, fold: int,
                        encoder: FeatureEncoder = None,
                        batch_size: int = 2048):
    """Build train/test JointDataset DataLoaders for one fold.

    Returns
    -------
    train_loader, test_loader, encoder
    """
    train_df = df[df["frac"] != fold].reset_index(drop=True)
    test_df = df[df["frac"] == fold].reset_index(drop=True)

    if encoder is None:
        encoder = FeatureEncoder(CONTINUOUS_FEATURES, CATEGORICAL_FEATURES)
        encoder.fit(train_df)

    def _make_dataset(sub_df):
        x_cont = encoder.transform_continuous(sub_df)
        x_cat = encoder.transform_categorical(sub_df)
        claim_nb = sub_df["ClaimNb"].values
        exposure = sub_df["Exposure"].values
        has_claim = (claim_nb > 0).astype(np.float32)
        severity = sub_df["Severity"].values.copy()
        severity[~(claim_nb > 0)] = 0.0
        return JointDataset(x_cont, x_cat, claim_nb, exposure, severity, has_claim)

    train_ds = _make_dataset(train_df)
    test_ds = _make_dataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, encoder
