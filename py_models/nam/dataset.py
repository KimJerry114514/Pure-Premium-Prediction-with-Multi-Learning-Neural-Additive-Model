"""Dataset & data utilities for NAM training on freMTPL2.

Handles:
  - Reading freMTPL2_prepared.csv
  - Continuous feature standardisation (zero-mean, unit-variance)
  - Categorical feature → integer encoding (for nn.Embedding)
  - 6-fold CV split via the pre-computed `frac` column
  - Separate datasets for  Frequency task  and  Severity task
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ── Feature definitions ─────────────────────────────────────────────────────
# Continuous features (Density already log-transformed in prepared CSV)
CONTINUOUS_FEATURES = ["BonusMalus", "Density"]
# Categorical features (VehPower kept as-is integers; VehAge bucketed to 3; DrivAge bucketed to 7)
CATEGORICAL_FEATURES = ["Area", "VehPower", "VehBrand", "Region", "VehGas", "VehAge", "DrivAge"]


# ── Encoders ────────────────────────────────────────────────────────────────

class FeatureEncoder:
    """Fit on training data; transform train / val / test consistently."""

    def __init__(self, continuous_cols: list, categorical_cols: list):
        self.continuous_cols = continuous_cols
        self.categorical_cols = categorical_cols
        # Fitted stats
        self.cont_mean = None
        self.cont_std = None
        self.cat_maps: dict[str, dict] = {}   # col → {value: int_index}
        self.cat_cardinalities: list[int] = []

    def fit(self, df: pd.DataFrame):
        """Compute means/stds and category mappings from training data."""
        # Continuous: z-score stats
        self.cont_mean = df[self.continuous_cols].mean().values.astype(np.float32)
        self.cont_std = df[self.continuous_cols].std().values.astype(np.float32)
        self.cont_std[self.cont_std < 1e-8] = 1.0  # avoid divide-by-zero

        # Categorical: build integer maps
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
            # Unseen categories get mapped to a dedicated "unknown" index = max+1
            max_idx = len(mapping)
            result[:, j] = df[col].map(lambda v, m=mapping, mx=max_idx: m.get(v, mx)).values
        return result


# ── Torch Datasets ──────────────────────────────────────────────────────────

class FrequencyDataset(Dataset):
    """All policies. Target = ClaimNb.  Exposure passed alongside."""

    def __init__(self, x_cont: np.ndarray, x_cat: np.ndarray,
                 claim_nb: np.ndarray, exposure: np.ndarray):
        self.x_cont = torch.from_numpy(x_cont).float()
        self.x_cat = torch.from_numpy(x_cat).long()
        self.y = torch.from_numpy(claim_nb.astype(np.float32))
        self.exposure = torch.from_numpy(exposure.astype(np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x_cont[idx], self.x_cat[idx], self.y[idx], self.exposure[idx]


class SeverityDataset(Dataset):
    """Only policies with ClaimNb > 0.  Target = Severity."""

    def __init__(self, x_cont: np.ndarray, x_cat: np.ndarray,
                 severity: np.ndarray):
        self.x_cont = torch.from_numpy(x_cont).float()
        self.x_cat = torch.from_numpy(x_cat).long()
        self.y = torch.from_numpy(severity.astype(np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x_cont[idx], self.x_cat[idx], self.y[idx]


# ── Data loading helpers ────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame:
    """Read the prepared CSV.  Density is already log-transformed."""
    df = pd.read_csv(csv_path)
    return df


def build_fold_datasets(df: pd.DataFrame, fold: int, encoder: FeatureEncoder = None,
                        batch_size: int = 2048, task: str = "freq"):
    """Build train/test DataLoaders for one fold.

    Parameters
    ----------
    df : full DataFrame with `frac` column  (values 1-6)
    fold : which fold to hold out as test  (1-6)
    encoder : if None, a new one is fitted on training data
    task : "freq" or "sev"
    batch_size : DataLoader batch size

    Returns
    -------
    train_loader, test_loader, encoder
    """
    train_df = df[df["frac"] != fold].reset_index(drop=True)
    test_df = df[df["frac"] == fold].reset_index(drop=True)

    # Fit encoder on training fold only
    if encoder is None:
        encoder = FeatureEncoder(CONTINUOUS_FEATURES, CATEGORICAL_FEATURES)
        encoder.fit(train_df)

    # Transform
    train_cont = encoder.transform_continuous(train_df)
    test_cont = encoder.transform_continuous(test_df)
    train_cat = encoder.transform_categorical(train_df)
    test_cat = encoder.transform_categorical(test_df)

    if task == "freq":
        train_ds = FrequencyDataset(train_cont, train_cat,
                                    train_df["ClaimNb"].values,
                                    train_df["Exposure"].values)
        test_ds = FrequencyDataset(test_cont, test_cat,
                                   test_df["ClaimNb"].values,
                                   test_df["Exposure"].values)
    elif task == "sev":
        # Only keep rows with claims
        train_mask = train_df["ClaimNb"] > 0
        test_mask = test_df["ClaimNb"] > 0
        train_ds = SeverityDataset(train_cont[train_mask],
                                   train_cat[train_mask],
                                   train_df.loc[train_mask, "Severity"].values)
        test_ds = SeverityDataset(test_cont[test_mask],
                                  test_cat[test_mask],
                                  test_df.loc[test_mask, "Severity"].values)
    else:
        raise ValueError(f"Unknown task: {task}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, encoder
