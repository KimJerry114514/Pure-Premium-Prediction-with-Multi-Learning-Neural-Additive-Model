"""MTL-NAM Hyperparameter Tuning.

Strategy:
  Phase 1 — Quick screen on fold 6 only (fastest fold, smallest sev test set)
             Grid over key hyperparameters, 20-30 combos
  Phase 2 — Top 3 configs from Phase 1 → full 6-fold CV

Usage:
    python py_models/mtl-nam/tune_mtl_nam.py
"""

import os
import sys
import time
import itertools
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from importlib import import_module
_cfg = import_module("py_models.mtl-nam.config")
MTLNAMConfig = _cfg.MTLNAMConfig

_train = import_module("py_models.mtl-nam.mtl_nam_train")
train_one_fold = _train.train_one_fold

_ds = import_module("py_models.mtl-nam.dataset")
load_data = _ds.load_data


# ═══════════════════════════════════════════════════════════════════════════
#  Hyperparameter search space
# ═══════════════════════════════════════════════════════════════════════════

GRID = {
    "hidden_size": [16, 32, 64],
    "embed_dim":   [4, 8],
    "dropout":     [0.0, 0.1],
    "lr":          [1e-3, 5e-4, 2e-4],
    "alpha":       [0.3, 0.5, 0.7],
    "output_reg":  [0.0, 1e-4],
    "l2_reg":      [0.0, 1e-5],
}

# Fixed params for all experiments
FIXED = {
    "num_epochs": 100,
    "batch_size": 2048,
    "lr_decay":   0.995,
    "patience":   10,
    "device":     "cuda",
}

# Intelligently prune grid: pick representative combos instead of full cartesian
# Full cartesian = 3*2*2*3*3*2*2 = 432 combos → too many
# We use a structured approach: vary 1-2 params at a time from a sensible default

def generate_search_configs():
    """Generate a smart subset of hyperparameter combos (~30 configs)."""
    configs = []

    # Baseline: current default
    default = {"hidden_size": 16, "embed_dim": 4, "dropout": 0.0,
               "lr": 1e-3, "alpha": 0.5, "output_reg": 0.0, "l2_reg": 0.0}
    configs.append(("baseline", default.copy()))

    # Sweep alpha (most important for MTL)
    for alpha in [0.2, 0.3, 0.4, 0.6, 0.7, 0.8]:
        c = default.copy()
        c["alpha"] = alpha
        configs.append((f"alpha={alpha}", c))

    # Sweep lr
    for lr in [5e-4, 2e-4, 5e-3]:
        c = default.copy()
        c["lr"] = lr
        configs.append((f"lr={lr}", c))

    # Sweep hidden_size
    for hs in [32, 64]:
        c = default.copy()
        c["hidden_size"] = hs
        configs.append((f"hs={hs}", c))

    # Sweep embed_dim
    for ed in [8, 16]:
        c = default.copy()
        c["embed_dim"] = ed
        configs.append((f"ed={ed}", c))

    # Sweep dropout
    for do in [0.05, 0.1, 0.2]:
        c = default.copy()
        c["dropout"] = do
        configs.append((f"do={do}", c))

    # Regularisation combos
    for oreg in [1e-4, 1e-3]:
        c = default.copy()
        c["output_reg"] = oreg
        configs.append((f"oreg={oreg}", c))

    for l2 in [1e-5, 1e-4]:
        c = default.copy()
        c["l2_reg"] = l2
        configs.append((f"l2={l2}", c))

    # Promising combos (wider net + lower lr + regularisation)
    promising = [
        {"hidden_size": 32, "embed_dim": 8, "dropout": 0.05,
         "lr": 5e-4, "alpha": 0.5, "output_reg": 0.0, "l2_reg": 0.0},
        {"hidden_size": 64, "embed_dim": 8, "dropout": 0.1,
         "lr": 2e-4, "alpha": 0.5, "output_reg": 0.0, "l2_reg": 0.0},
        {"hidden_size": 32, "embed_dim": 4, "dropout": 0.0,
         "lr": 5e-4, "alpha": 0.3, "output_reg": 0.0, "l2_reg": 0.0},
        {"hidden_size": 32, "embed_dim": 4, "dropout": 0.0,
         "lr": 5e-4, "alpha": 0.7, "output_reg": 0.0, "l2_reg": 0.0},
        {"hidden_size": 32, "embed_dim": 8, "dropout": 0.1,
         "lr": 5e-4, "alpha": 0.3, "output_reg": 1e-4, "l2_reg": 1e-5},
        {"hidden_size": 64, "embed_dim": 4, "dropout": 0.1,
         "lr": 2e-4, "alpha": 0.5, "output_reg": 1e-4, "l2_reg": 0.0},
    ]
    for i, p in enumerate(promising):
        configs.append((f"combo_{i+1}", p))

    return configs


# ═══════════════════════════════════════════════════════════════════════════
#  Phase 1: Quick screen on fold 6
# ═══════════════════════════════════════════════════════════════════════════

def phase1_screen(df, configs, eval_fold=6):
    """Run each config on a single fold and collect metrics."""
    print(f"\n{'='*70}")
    print(f"  Phase 1: Quick screening — {len(configs)} configs × fold {eval_fold}")
    print(f"{'='*70}\n")

    results = []
    for i, (name, params) in enumerate(configs):
        print(f"\n--- Config {i+1}/{len(configs)}: {name} ---")
        cfg = MTLNAMConfig(**{**FIXED, **params})

        t0 = time.time()
        res = train_one_fold(fold=eval_fold, df=df, cfg=cfg)
        elapsed = time.time() - t0

        row = {
            "config_name": name,
            **params,
            "freq_nll": res["freq_metrics"]["nll"],
            "freq_rmse": res["freq_metrics"]["rmse"],
            "freq_mae": res["freq_metrics"]["mae"],
            "sev_nll": res["sev_metrics"]["nll"],
            "sev_rmse": res["sev_metrics"]["rmse"],
            "sev_mae": res["sev_metrics"]["mae"],
            "joint_val": cfg.alpha * res["freq_metrics"]["nll"] +
                         (1 - cfg.alpha) * res["sev_metrics"]["nll"],
            "time_s": elapsed,
        }
        results.append(row)
        print(f"  → freq NLL={row['freq_nll']:.5f}  sev NLL={row['sev_nll']:.5f}  "
              f"joint={row['joint_val']:.5f}  ({elapsed:.0f}s)")

    results_df = pd.DataFrame(results)
    return results_df


# ═══════════════════════════════════════════════════════════════════════════
#  Phase 2: Full 6-fold CV for top configs
# ═══════════════════════════════════════════════════════════════════════════

def phase2_full_cv(df, top_configs, n_folds=6):
    """Run full 6-fold CV for each top config."""
    print(f"\n{'='*70}")
    print(f"  Phase 2: Full {n_folds}-fold CV — {len(top_configs)} configs")
    print(f"{'='*70}")

    all_results = []
    for name, params in top_configs:
        print(f"\n=== Full CV: {name} ===")
        cfg = MTLNAMConfig(**{**FIXED, **params})

        fold_metrics = []
        t0 = time.time()
        for fold in range(1, n_folds + 1):
            res = train_one_fold(fold=fold, df=df, cfg=cfg)
            fold_metrics.append({
                "fold": fold,
                "freq_nll": res["freq_metrics"]["nll"],
                "freq_rmse": res["freq_metrics"]["rmse"],
                "freq_mae": res["freq_metrics"]["mae"],
                "sev_nll": res["sev_metrics"]["nll"],
                "sev_rmse": res["sev_metrics"]["rmse"],
                "sev_mae": res["sev_metrics"]["mae"],
            })
        elapsed = time.time() - t0

        fold_df = pd.DataFrame(fold_metrics)
        means = fold_df.drop(columns="fold").mean()

        row = {
            "config_name": name,
            **params,
            "freq_nll_mean": means["freq_nll"],
            "freq_rmse_mean": means["freq_rmse"],
            "freq_mae_mean": means["freq_mae"],
            "sev_nll_mean": means["sev_nll"],
            "sev_rmse_mean": means["sev_rmse"],
            "sev_mae_mean": means["sev_mae"],
            "total_time_s": elapsed,
        }
        all_results.append(row)
        print(f"\n  {name} 6-fold avg — "
              f"freq NLL={means['freq_nll']:.5f} RMSE={means['freq_rmse']:.4f} MAE={means['freq_mae']:.5f}  "
              f"sev NLL={means['sev_nll']:.5f} RMSE={means['sev_rmse']:.2f} MAE={means['sev_mae']:.2f}  "
              f"({elapsed:.0f}s)")

    return pd.DataFrame(all_results)


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    output_dir = "py_models/outputs_mtl-nam"
    os.makedirs(output_dir, exist_ok=True)

    print("Loading data...")
    df = load_data("data/processed/freMTPL2_prepared.csv")
    print(f"  {len(df)} rows, {(df['ClaimNb']>0).sum()} with claims\n")

    configs = generate_search_configs()
    print(f"Generated {len(configs)} configs for screening")

    # Phase 1
    phase1_df = phase1_screen(df, configs)
    phase1_df = phase1_df.sort_values("joint_val")
    phase1_path = os.path.join(output_dir, "tune_phase1_results.csv")
    phase1_df.to_csv(phase1_path, index=False)
    print(f"\n  Phase 1 results saved to {phase1_path}")

    print(f"\n{'='*70}")
    print("  Phase 1 — Top 5 configs by joint validation loss:")
    print(f"{'='*70}")
    top5 = phase1_df.head(5)
    for _, row in top5.iterrows():
        print(f"  {row['config_name']:20s}  freq_nll={row['freq_nll']:.5f}  "
              f"sev_nll={row['sev_nll']:.5f}  joint={row['joint_val']:.5f}")

    # Phase 2: top 3
    top3_names = phase1_df.head(3)["config_name"].tolist()
    top3_configs = [(name, params) for name, params in configs if name in top3_names]

    phase2_df = phase2_full_cv(df, top3_configs)
    phase2_path = os.path.join(output_dir, "tune_phase2_results.csv")
    phase2_df.to_csv(phase2_path, index=False)

    print(f"\n{'='*70}")
    print("  Phase 2 — Full 6-fold CV results:")
    print(f"{'='*70}")
    for _, row in phase2_df.iterrows():
        print(f"  {row['config_name']:20s}  "
              f"freq NLL={row['freq_nll_mean']:.5f}  sev NLL={row['sev_nll_mean']:.5f}")

    print(f"\n  Results saved to {phase2_path}")
    print(f"\nAll done — {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
