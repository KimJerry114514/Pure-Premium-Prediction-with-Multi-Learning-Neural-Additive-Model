"""Shape-function & SHAP visualisation for trained MTL-NAM models.

Produces per-task:
  1. Shape function curves f_j(x_j) — learned non-linear effects
  2. Feature importance (subnet output variance)
  3. SHAP dependence plots + beeswarm + summary

Usage (after training):
    python -m py_models.mtl-nam.visualise
    python -m py_models.mtl-nam.visualise --no_shap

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

from importlib import import_module
_model_mod = import_module("py_models.mtl-nam.mtl_nam_model")
MTLNAM = _model_mod.MTLNAM

_ds = import_module("py_models.mtl-nam.dataset")
load_data = _ds.load_data
CONTINUOUS_FEATURES = _ds.CONTINUOUS_FEATURES
CATEGORICAL_FEATURES = _ds.CATEGORICAL_FEATURES
FeatureEncoder = _ds.FeatureEncoder


# ═════════════════════════════════════════════════════════════════════════════
# 1. Shape-function curves
# ═════════════════════════════════════════════════════════════════════════════

def _prepare_encoder(df: pd.DataFrame, fold: int) -> FeatureEncoder:
    train_df = df[df["frac"] != fold].reset_index(drop=True)
    enc = FeatureEncoder(CONTINUOUS_FEATURES, CATEGORICAL_FEATURES)
    enc.fit(train_df)
    return enc


def plot_continuous_shape(model, encoder, feat_idx, feat_name,
                          df, task, ax=None, grid_n=500):
    """Plot shape function f_j for a continuous feature, weighted by task."""
    vals = df[feat_name].values
    grid = np.linspace(vals.min(), vals.max(), grid_n).astype(np.float32)
    mean = encoder.cont_mean[feat_idx]
    std = encoder.cont_std[feat_idx]
    grid_std = (grid - mean) / std

    x_cont_dummy = torch.zeros(grid_n, len(CONTINUOUS_FEATURES))
    x_cont_dummy[:, feat_idx] = torch.from_numpy(grid_std)
    x_cat_dummy = torch.zeros(grid_n, len(CATEGORICAL_FEATURES)).long()

    with torch.no_grad():
        _, _, shape_out = model(x_cont_dummy, x_cat_dummy)
    fj_raw = shape_out[feat_idx].squeeze().numpy()

    # Apply task-specific weight
    if task == "freq":
        w = model.w_freq[feat_idx].item()
    else:
        w = model.w_sev[feat_idx].item()
    fj = fj_raw * w

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 2.5))
    ax.plot(grid, fj, linewidth=1.2)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel(feat_name)
    ax.set_ylabel(f"$w \\cdot f$({feat_name})")
    ax.set_title(f"Shape — {feat_name}")
    return ax


def plot_categorical_shape(model, encoder, cat_idx, feat_name,
                            task, ax=None):
    """Plot shape function f_j for a categorical feature, weighted by task."""
    mapping = encoder.cat_maps[feat_name]
    labels = sorted(mapping.keys(), key=lambda k: mapping[k])
    indices = np.array([mapping[l] for l in labels], dtype=np.int64)

    n = len(indices)
    x_cont_dummy = torch.zeros(n, len(CONTINUOUS_FEATURES))
    x_cat_dummy = torch.zeros(n, len(CATEGORICAL_FEATURES)).long()
    x_cat_dummy[:, cat_idx] = torch.from_numpy(indices)

    shape_global_idx = len(CONTINUOUS_FEATURES) + cat_idx

    with torch.no_grad():
        _, _, shape_out = model(x_cont_dummy, x_cat_dummy)
    fj_raw = shape_out[shape_global_idx].squeeze().numpy()

    if task == "freq":
        w = model.w_freq[shape_global_idx].item()
    else:
        w = model.w_sev[shape_global_idx].item()
    fj = fj_raw * w

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 2.5))
    ax.bar(range(n), fj)
    ax.set_xticks(range(n))
    ax.set_xticklabels([str(l) for l in labels], rotation=45, ha="right", fontsize=7)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel(feat_name)
    ax.set_ylabel(f"$w \\cdot f$({feat_name})")
    ax.set_title(f"Shape — {feat_name}")
    return ax


def plot_all_shapes(model, encoder, df, save_dir, task, task_label):
    """Plot shape functions for every feature and save."""
    n_cont = len(CONTINUOUS_FEATURES)
    n_cat = len(CATEGORICAL_FEATURES)
    n_total = n_cont + n_cat

    ncols = min(3, n_total)
    nrows = (n_total + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3 * nrows))
    axes = np.array(axes).flatten()

    idx = 0
    for i, name in enumerate(CONTINUOUS_FEATURES):
        plot_continuous_shape(model, encoder, i, name, df, task, ax=axes[idx])
        idx += 1
    for i, name in enumerate(CATEGORICAL_FEATURES):
        plot_categorical_shape(model, encoder, i, name, task, ax=axes[idx])
        idx += 1

    for j in range(idx, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"MTL-NAM Shape Functions — {task_label}", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"shape_functions_{task_label}.png"))
    plt.close(fig)
    print(f"  Saved: shape_functions_{task_label}.png")

    # Individual plots
    for i, name in enumerate(CONTINUOUS_FEATURES):
        fig_i, ax_i = plt.subplots(figsize=(4, 2.5))
        plot_continuous_shape(model, encoder, i, name, df, task, ax=ax_i)
        fig_i.tight_layout()
        fig_i.savefig(os.path.join(save_dir, f"shape_{task_label}_{name}.png"))
        plt.close(fig_i)

    for i, name in enumerate(CATEGORICAL_FEATURES):
        fig_i, ax_i = plt.subplots(figsize=(4, 2.5))
        plot_categorical_shape(model, encoder, i, name, task, ax=ax_i)
        fig_i.tight_layout()
        fig_i.savefig(os.path.join(save_dir, f"shape_{task_label}_{name}.png"))
        plt.close(fig_i)


# ═════════════════════════════════════════════════════════════════════════════
# 2. Feature importance
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_feature_importance(model, encoder, df, fold, task):
    """Importance = Var(w_j · f_j) over test fold."""
    test_df = df[df["frac"] == fold].reset_index(drop=True)
    x_cont = torch.from_numpy(encoder.transform_continuous(test_df)).float()
    x_cat = torch.from_numpy(encoder.transform_categorical(test_df)).long()

    _, _, shape_out = model(x_cont, x_cat)

    if task == "freq":
        weights = model.w_freq
    else:
        weights = model.w_sev

    names = list(CONTINUOUS_FEATURES) + list(CATEGORICAL_FEATURES)
    variances = []
    for j, out in enumerate(shape_out):
        weighted = out.squeeze() * weights[j].item()
        variances.append(weighted.var().item())

    imp = pd.DataFrame({"feature": names, "variance": variances})
    imp = imp.sort_values("variance", ascending=False).reset_index(drop=True)
    return imp


def plot_feature_importance(imp_df, save_dir, task_label):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(imp_df["feature"], imp_df["variance"])
    ax.set_xlabel("Weighted subnet output variance")
    ax.set_title(f"Feature Importance — {task_label}")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"feature_importance_{task_label}.png"))
    plt.close(fig)
    print(f"  Saved: feature_importance_{task_label}.png")


# ═════════════════════════════════════════════════════════════════════════════
# 3. SHAP
# ═════════════════════════════════════════════════════════════════════════════

class MTLNAMWrapper:
    """Wraps MTL-NAM for SHAP: returns eta for a specific task."""

    def __init__(self, model, encoder, task):
        self.model = model
        self.task = task
        self.model.eval()

    def __call__(self, X):
        n_cont = len(CONTINUOUS_FEATURES)
        x_cont = torch.from_numpy(X[:, :n_cont].astype(np.float32))
        x_cat = torch.from_numpy(X[:, n_cont:].astype(np.int64))
        with torch.no_grad():
            eta_freq, eta_sev, _ = self.model(x_cont, x_cat)
        if self.task == "freq":
            return eta_freq.numpy()
        else:
            return eta_sev.numpy()


def compute_shap_values(model, encoder, df, fold, task,
                        n_background=500):
    import shap

    test_df = df[df["frac"] == fold].reset_index(drop=True)
    x_cont = encoder.transform_continuous(test_df)
    x_cat = encoder.transform_categorical(test_df)
    X = np.hstack([x_cont, x_cat])

    feature_names = list(CONTINUOUS_FEATURES) + list(CATEGORICAL_FEATURES)

    rng = np.random.RandomState(42)
    bg_idx = rng.choice(len(X), size=min(n_background, len(X)), replace=False)
    n_kmeans = min(50, len(bg_idx))
    background = shap.kmeans(X[bg_idx], n_kmeans)

    wrapper = MTLNAMWrapper(model, encoder, task=task)
    explainer = shap.KernelExplainer(wrapper, background)

    n_explain = min(2000, len(X))
    explain_idx = rng.choice(len(X), size=n_explain, replace=False)
    X_explain = X[explain_idx]

    print(f"  Computing SHAP values ({task}) for {n_explain} samples "
          f"(background={n_kmeans} kmeans clusters) ...")
    shap_values = explainer.shap_values(X_explain, silent=True)

    return shap_values, X_explain, feature_names


def plot_shap_dependence(shap_values, X, feature_names, save_dir, task_label):
    import shap

    for i, name in enumerate(feature_names):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.scatter(X[:, i], shap_values[:, i], s=3, alpha=0.3)
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_xlabel(name)
        ax.set_ylabel("SHAP value")
        ax.set_title(f"SHAP Dependence — {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f"shap_dep_{task_label}_{name}.png"))
        plt.close(fig)

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, feature_names=feature_names,
                      plot_type="dot", show=False)
    plt.title(f"SHAP Bee Swarm — {task_label}")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"shap_beeswarm_{task_label}.png"))
    plt.close("all")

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
    p = argparse.ArgumentParser(description="MTL-NAM Visualisation")
    p.add_argument("--fold", type=int, default=6)
    p.add_argument("--data_path", type=str,
                   default="data/processed/freMTPL2_prepared.csv")
    p.add_argument("--output_dir", type=str, default="py_models/outputs_mtl-nam")
    p.add_argument("--no_shap", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    _cfg = import_module("py_models.mtl-nam.config")
    MTLNAMConfig = _cfg.MTLNAMConfig
    cfg = MTLNAMConfig()

    df = load_data(args.data_path)
    encoder = _prepare_encoder(df, fold=args.fold)

    model = MTLNAM(
        num_continuous=len(CONTINUOUS_FEATURES),
        cat_cardinalities=encoder.cat_cardinalities,
        hidden_size=cfg.hidden_size,
        embed_dim=cfg.embed_dim,
    )
    model_path = os.path.join(args.output_dir, f"mtl_nam_model_fold{args.fold}.pt")
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    print(f"Loaded model: {model_path}")

    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    for task, task_label in [("freq", "Frequency"), ("sev", "Severity")]:
        print(f"\n  --- {task_label} ---")
        plot_all_shapes(model, encoder, df, fig_dir, task, task_label)

        imp = compute_feature_importance(model, encoder, df, fold=args.fold, task=task)
        print(imp.to_string(index=False))
        plot_feature_importance(imp, fig_dir, task_label)

        if not args.no_shap:
            sv, X_exp, fnames = compute_shap_values(
                model, encoder, df, fold=args.fold, task=task)
            plot_shap_dependence(sv, X_exp, fnames, fig_dir, task_label)

    print("\n  Visualisation complete.")


if __name__ == "__main__":
    main()
