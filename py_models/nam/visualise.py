"""Shape-function & SHAP visualisation for trained NAM models.

Produces two types of plots per feature:
  1. Shape function curve  f_j(x_j)   — the learned non-linear effect
  2. SHAP Dependence Plot               — feature value vs. SHAP contribution

Usage (after training):
    python -m py_models.nam.visualise --task freq --fold 6
    python -m py_models.nam.visualise --task sev  --fold 6

Figures are saved to  <output_dir>/figures/
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "axes.spines.right": False,
    "axes.spines.top": False,
})

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from py_models.nam.nam_model import NAM
from py_models.nam.dataset import (
    load_data, CONTINUOUS_FEATURES, CATEGORICAL_FEATURES, FeatureEncoder,
)


# ═════════════════════════════════════════════════════════════════════════════
# 1. Shape-function curves
# ═════════════════════════════════════════════════════════════════════════════

def _prepare_encoder(df: pd.DataFrame, fold: int) -> FeatureEncoder:
    """Fit encoder on training portion of fold (same logic as training)."""
    train_df = df[df["frac"] != fold].reset_index(drop=True)
    enc = FeatureEncoder(CONTINUOUS_FEATURES, CATEGORICAL_FEATURES)
    enc.fit(train_df)
    return enc


def plot_continuous_shape(model: NAM, encoder: FeatureEncoder,
                          feat_idx: int, feat_name: str,
                          df: pd.DataFrame, ax=None, grid_n=500):
    """Plot shape function f_j for a continuous feature."""
    vals = df[feat_name].values
    grid = np.linspace(vals.min(), vals.max(), grid_n).astype(np.float32)
    # standardise the same way as training
    mean = encoder.cont_mean[feat_idx]
    std = encoder.cont_std[feat_idx]
    grid_std = (grid - mean) / std

    x_cont_dummy = torch.zeros(grid_n, len(CONTINUOUS_FEATURES))
    x_cont_dummy[:, feat_idx] = torch.from_numpy(grid_std)
    x_cat_dummy = torch.zeros(grid_n, len(CATEGORICAL_FEATURES)).long()

    with torch.no_grad():
        _, shape_out = model(x_cont_dummy, x_cat_dummy)
    fj = shape_out[feat_idx].squeeze().numpy()

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 2.5))
    ax.plot(grid, fj, linewidth=1.2)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel(feat_name)
    ax.set_ylabel(f"f({feat_name})")
    ax.set_title(f"Shape function — {feat_name}")
    return ax


def plot_categorical_shape(model: NAM, encoder: FeatureEncoder,
                            cat_idx: int, feat_name: str, ax=None):
    """Plot shape function f_j for a categorical feature (bar chart)."""
    mapping = encoder.cat_maps[feat_name]
    labels = sorted(mapping.keys(), key=lambda k: mapping[k])
    indices = np.array([mapping[l] for l in labels], dtype=np.int64)

    n = len(indices)
    x_cont_dummy = torch.zeros(n, len(CONTINUOUS_FEATURES))
    x_cat_dummy = torch.zeros(n, len(CATEGORICAL_FEATURES)).long()
    x_cat_dummy[:, cat_idx] = torch.from_numpy(indices)

    shape_global_idx = len(CONTINUOUS_FEATURES) + cat_idx

    with torch.no_grad():
        _, shape_out = model(x_cont_dummy, x_cat_dummy)
    fj = shape_out[shape_global_idx].squeeze().numpy()

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 2.5))
    ax.bar(range(n), fj)
    ax.set_xticks(range(n))
    ax.set_xticklabels([str(l) for l in labels], rotation=45, ha="right", fontsize=7)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel(feat_name)
    ax.set_ylabel(f"f({feat_name})")
    ax.set_title(f"Shape function — {feat_name}")
    return ax


def plot_all_shapes(model: NAM, encoder: FeatureEncoder,
                    df: pd.DataFrame, save_dir: str, task_label: str):
    """Plot shape functions for every feature and save to files."""
    n_cont = len(CONTINUOUS_FEATURES)
    n_cat = len(CATEGORICAL_FEATURES)
    n_total = n_cont + n_cat

    ncols = min(3, n_total)
    nrows = (n_total + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3 * nrows))
    axes = np.array(axes).flatten()

    idx = 0
    for i, name in enumerate(CONTINUOUS_FEATURES):
        plot_continuous_shape(model, encoder, i, name, df, ax=axes[idx])
        idx += 1
    for i, name in enumerate(CATEGORICAL_FEATURES):
        plot_categorical_shape(model, encoder, i, name, ax=axes[idx])
        idx += 1

    # Hide unused axes
    for j in range(idx, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"NAM Shape Functions — {task_label}", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"shape_functions_{task_label}.png"))
    plt.close(fig)
    print(f"  Saved: shape_functions_{task_label}.png")

    # Also save individual plots
    for i, name in enumerate(CONTINUOUS_FEATURES):
        fig_i, ax_i = plt.subplots(figsize=(4, 2.5))
        plot_continuous_shape(model, encoder, i, name, df, ax=ax_i)
        fig_i.tight_layout()
        fig_i.savefig(os.path.join(save_dir, f"shape_{task_label}_{name}.png"))
        plt.close(fig_i)

    for i, name in enumerate(CATEGORICAL_FEATURES):
        fig_i, ax_i = plt.subplots(figsize=(4, 2.5))
        plot_categorical_shape(model, encoder, i, name, ax=ax_i)
        fig_i.tight_layout()
        fig_i.savefig(os.path.join(save_dir, f"shape_{task_label}_{name}.png"))
        plt.close(fig_i)


# ═════════════════════════════════════════════════════════════════════════════
# 2. Feature importance (subnet variance)
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_feature_importance(model: NAM, encoder: FeatureEncoder,
                                df: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Compute importance as Var(f_j) over the test fold."""
    test_df = df[df["frac"] == fold].reset_index(drop=True)
    x_cont = torch.from_numpy(encoder.transform_continuous(test_df)).float()
    x_cat = torch.from_numpy(encoder.transform_categorical(test_df)).long()

    _, shape_out = model(x_cont, x_cat)

    names = list(CONTINUOUS_FEATURES) + list(CATEGORICAL_FEATURES)
    variances = [out.squeeze().var().item() for out in shape_out]

    imp = pd.DataFrame({"feature": names, "variance": variances})
    imp = imp.sort_values("variance", ascending=False).reset_index(drop=True)
    return imp


def plot_feature_importance(imp_df: pd.DataFrame, save_dir: str, task_label: str):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(imp_df["feature"], imp_df["variance"])
    ax.set_xlabel("Subnet output variance")
    ax.set_title(f"Feature Importance — {task_label}")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"feature_importance_{task_label}.png"))
    plt.close(fig)
    print(f"  Saved: feature_importance_{task_label}.png")


# ═════════════════════════════════════════════════════════════════════════════
# 3. SHAP Dependence Plots
# ═════════════════════════════════════════════════════════════════════════════

class NAMWrapper:
    """Wraps NAM for SHAP: takes a 2-D numpy array and returns predictions."""

    def __init__(self, model: NAM, encoder: FeatureEncoder, task: str):
        self.model = model
        self.encoder = encoder
        self.task = task
        self.model.eval()

    def __call__(self, X: np.ndarray) -> np.ndarray:
        n_cont = len(CONTINUOUS_FEATURES)
        x_cont = torch.from_numpy(X[:, :n_cont].astype(np.float32))
        x_cat = torch.from_numpy(X[:, n_cont:].astype(np.int64))
        with torch.no_grad():
            eta, _ = self.model(x_cont, x_cat)
        return eta.numpy()


def compute_shap_values(model: NAM, encoder: FeatureEncoder,
                        df: pd.DataFrame, fold: int,
                        n_background: int = 500):
    """Compute SHAP values using KernelExplainer on the test fold."""
    import shap

    test_df = df[df["frac"] == fold].reset_index(drop=True)
    x_cont = encoder.transform_continuous(test_df)
    x_cat = encoder.transform_categorical(test_df)
    X = np.hstack([x_cont, x_cat])

    feature_names = list(CONTINUOUS_FEATURES) + list(CATEGORICAL_FEATURES)

    # Use a subsample as background, then summarise with k-means
    rng = np.random.RandomState(42)
    bg_idx = rng.choice(len(X), size=min(n_background, len(X)), replace=False)
    n_kmeans = min(50, len(bg_idx))
    background = shap.kmeans(X[bg_idx], n_kmeans)

    wrapper = NAMWrapper(model, encoder, task="eta")
    explainer = shap.KernelExplainer(wrapper, background)

    # Explain a manageable subset
    n_explain = min(2000, len(X))
    explain_idx = rng.choice(len(X), size=n_explain, replace=False)
    X_explain = X[explain_idx]

    print(f"  Computing SHAP values for {n_explain} samples "
          f"(background={n_kmeans} kmeans clusters) ...")
    shap_values = explainer.shap_values(X_explain, silent=True)

    return shap_values, X_explain, feature_names


def plot_shap_dependence(shap_values: np.ndarray, X: np.ndarray,
                         feature_names: list, save_dir: str, task_label: str):
    """SHAP dependence plot for each feature."""
    import shap

    for i, name in enumerate(feature_names):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.scatter(X[:, i], shap_values[:, i], s=3, alpha=0.3)
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_xlabel(name)
        ax.set_ylabel(f"SHAP value")
        ax.set_title(f"SHAP Dependence — {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f"shap_dep_{task_label}_{name}.png"))
        plt.close(fig)

    # Bee Swarm Plot (蜂群图)
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, feature_names=feature_names,
                      plot_type="dot", show=False)
    plt.title(f"SHAP Bee Swarm — {task_label}")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"shap_beeswarm_{task_label}.png"))
    plt.close("all")

    # Summary bar plot
    plt.figure(figsize=(6, 4))
    shap.summary_plot(shap_values, X, feature_names=feature_names,
                      plot_type="bar", show=False)
    plt.title(f"SHAP Summary — {task_label}")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"shap_summary_{task_label}.png"))
    plt.close("all")
    print(f"  Saved: SHAP plots for {task_label}")


# ═════════════════════════════════════════════════════════════════════════════
# CLI entry
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="NAM Visualisation")
    p.add_argument("--task", type=str, default="freq", choices=["freq", "sev"])
    p.add_argument("--fold", type=int, default=6,
                   help="Which fold's model to use for visualisation")
    p.add_argument("--data_path", type=str,
                   default="data/processed/freMTPL2_prepared.csv")
    p.add_argument("--model_path", type=str, default=None,
                   help="Path to saved model state dict. "
                        "Default: <output_dir>/nam_{task}_model_fold{fold}.pt")
    p.add_argument("--output_dir", type=str, default="py_models/outputs_nam")
    p.add_argument("--no_shap", action="store_true",
                   help="Skip SHAP computation (faster)")
    p.add_argument("--shap_bg", type=int, default=500,
                   help="SHAP background sample size")
    return p.parse_args()


def main():
    args = parse_args()
    task_label = "Frequency" if args.task == "freq" else "Severity"

    df = load_data(args.data_path)
    encoder = _prepare_encoder(df, fold=args.fold)

    # Load model
    model = NAM(
        num_continuous=len(CONTINUOUS_FEATURES),
        cat_cardinalities=encoder.cat_cardinalities,
    )
    model_path = args.model_path or os.path.join(
        args.output_dir, f"nam_{args.task}_model_fold{args.fold}.pt")
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    print(f"Loaded model: {model_path}")

    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # ── Shape functions ──
    print("Plotting shape functions ...")
    plot_all_shapes(model, encoder, df, fig_dir, task_label)

    # ── Feature importance ──
    print("Computing feature importance ...")
    imp = compute_feature_importance(model, encoder, df, args.fold)
    print(imp.to_string(index=False))
    plot_feature_importance(imp, fig_dir, task_label)

    # ── SHAP ──
    if not args.no_shap:
        print("Computing SHAP values ...")
        sv, X_exp, fnames = compute_shap_values(
            model, encoder, df, args.fold, n_background=args.shap_bg)
        plot_shap_dependence(sv, X_exp, fnames, fig_dir, task_label)
    else:
        print("SHAP skipped (--no_shap)")

    print("Done.")


if __name__ == "__main__":
    main()
