"""NAM baseline — one-command pipeline.

Trains freq & sev, computes pure premium, then generates visualisations.

Usage (from project root):
    # 1. Train + predict + visualise  (default hyper-parameters)
    python -m py_models.nam.run_nam

    # 2. Override hyper-parameters via CLI
    python -m py_models.nam.run_nam --lr 5e-4 --dropout 0.1 --num_epochs 200

    # 3. Load hyper-parameters from a JSON config file
    python -m py_models.nam.run_nam --cfg py_models/nam/my_config.json

    # 4. Skip SHAP (faster)
    python -m py_models.nam.run_nam --no_shap

Steps executed in order:
    1) Train frequency  NAM  (6-fold CV)
    2) Train severity   NAM  (6-fold CV)
    3) Combine predictions → pure premium
    4) Visualise shape functions + SHAP
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from py_models.nam.config import NAMConfig


def parse_args():
    p = argparse.ArgumentParser(
        description="NAM baseline: train → predict → visualise")
    p.add_argument("--cfg", type=str, default=None,
                   help="JSON config path")
    p.add_argument("--no_shap", action="store_true",
                   help="Skip SHAP computation")
    p.add_argument("--skip_train", action="store_true",
                   help="Skip training, only predict + visualise")
    # Config field overrides
    for fld, info in NAMConfig.__dataclass_fields__.items():
        tp = info.type
        if tp is int:
            p.add_argument(f"--{fld}", type=int, default=None)
        elif tp is float:
            p.add_argument(f"--{fld}", type=float, default=None)
        elif tp is str:
            p.add_argument(f"--{fld}", type=str, default=None)
    return p.parse_args()


def build_config(args) -> NAMConfig:
    if args.cfg:
        cfg = NAMConfig.load(args.cfg)
    else:
        cfg = NAMConfig()
    for fld in NAMConfig.__dataclass_fields__:
        val = getattr(args, fld, None)
        if val is not None:
            setattr(cfg, fld, val)
    if cfg.device == "auto":
        import torch
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


def main():
    args = parse_args()
    cfg = build_config(args)
    os.makedirs(cfg.output_dir, exist_ok=True)
    cfg.save(os.path.join(cfg.output_dir, "nam_run_config.json"))

    if not args.skip_train:
        # ── Step 1: Frequency training ──
        print("\n" + "=" * 70)
        print("  STEP 1 / 4 :  Training NAM — Frequency")
        print("=" * 70)
        from py_models.nam.nam_train_freq import train_one_fold as train_freq_fold
        from py_models.nam.dataset import load_data, CONTINUOUS_FEATURES
        from py_models.nam.losses import compute_metrics_freq
        import numpy as np, pandas as pd, torch, time

        df = load_data(cfg.data_path)
        print(f"Data: {len(df)} rows")

        t0 = time.time()
        freq_results = []
        for fold in range(1, 7):
            res = train_freq_fold(fold, df, cfg)
            freq_results.append(res)

        oof_freq = pd.DataFrame({
            "IDpol": np.concatenate([r["test_idx"] for r in freq_results]),
            "freq_pred_nam": np.concatenate([r["freq_pred"] for r in freq_results]),
        }).sort_values("IDpol").reset_index(drop=True)
        oof_freq.to_csv(os.path.join(cfg.output_dir, "nam_freq_oof_preds.csv"), index=False)

        freq_metrics = pd.DataFrame([{"fold": r["fold"], **r["metrics"]} for r in freq_results])
        freq_mean = freq_metrics.drop(columns="fold").mean()
        freq_metrics.to_csv(os.path.join(cfg.output_dir, "nam_freq_cv_metrics.csv"), index=False)
        torch.save(freq_results[-1]["model"].state_dict(),
                   os.path.join(cfg.output_dir, "nam_freq_model_fold6.pt"))
        print(f"\n  Freq 6-fold avg — NLL={freq_mean['nll']:.4f}  "
              f"RMSE={freq_mean['rmse']:.4f}  MAE={freq_mean['mae']:.4f}  "
              f"({time.time()-t0:.0f}s)")

        # ── Step 2: Severity training ──
        print("\n" + "=" * 70)
        print("  STEP 2 / 4 :  Training NAM — Severity")
        print("=" * 70)
        from py_models.nam.nam_train_sev import train_one_fold as train_sev_fold

        t1 = time.time()
        sev_results = []
        for fold in range(1, 7):
            res = train_sev_fold(fold, df, cfg)
            sev_results.append(res)

        oof_sev = pd.DataFrame({
            "IDpol": np.concatenate([r["test_idx"] for r in sev_results]),
            "sev_pred_nam": np.concatenate([r["sev_pred"] for r in sev_results]),
        }).sort_values("IDpol").reset_index(drop=True)
        oof_sev.to_csv(os.path.join(cfg.output_dir, "nam_sev_oof_preds.csv"), index=False)

        sev_metrics = pd.DataFrame([{"fold": r["fold"], **r["metrics"]} for r in sev_results])
        sev_mean = sev_metrics.drop(columns="fold").mean()
        sev_metrics.to_csv(os.path.join(cfg.output_dir, "nam_sev_cv_metrics.csv"), index=False)
        torch.save(sev_results[-1]["model"].state_dict(),
                   os.path.join(cfg.output_dir, "nam_sev_model_fold6.pt"))
        print(f"\n  Sev 6-fold avg — NLL={sev_mean['nll']:.4f}  "
              f"RMSE={sev_mean['rmse']:.4f}  MAE={sev_mean['mae']:.4f}  "
              f"({time.time()-t1:.0f}s)")

    # ── Step 3: Combine pure premium ──
    print("\n" + "=" * 70)
    print("  STEP 3 / 4 :  Computing pure premium")
    print("=" * 70)
    from py_models.nam.nam_predict import main as predict_main
    predict_main()

    # ── Step 4: Visualisation ──
    print("\n" + "=" * 70)
    print("  STEP 4 / 4 :  Visualisation")
    print("=" * 70)
    from py_models.nam.visualise import (
        plot_all_shapes, compute_feature_importance, plot_feature_importance,
        compute_shap_values, plot_shap_dependence, _prepare_encoder,
    )
    from py_models.nam.nam_model import NAM
    from py_models.nam.dataset import load_data, CONTINUOUS_FEATURES, CATEGORICAL_FEATURES
    import torch

    df = load_data(cfg.data_path)
    fig_dir = os.path.join(cfg.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    for task, label in [("freq", "Frequency"), ("sev", "Severity")]:
        print(f"\n  --- {label} ---")
        encoder = _prepare_encoder(df, fold=6)
        model = NAM(num_continuous=len(CONTINUOUS_FEATURES),
                     cat_cardinalities=encoder.cat_cardinalities,
                     hidden_size=cfg.hidden_size, embed_dim=cfg.embed_dim)
        model_path = os.path.join(cfg.output_dir, f"nam_{task}_model_fold6.pt")
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        model.eval()

        plot_all_shapes(model, encoder, df, fig_dir, label)

        imp = compute_feature_importance(model, encoder, df, fold=6)
        print(imp.to_string(index=False))
        plot_feature_importance(imp, fig_dir, label)

        if not args.no_shap:
            sv, X_exp, fnames = compute_shap_values(model, encoder, df, fold=6)
            plot_shap_dependence(sv, X_exp, fnames, fig_dir, label)

    print("\n" + "=" * 70)
    print("  ALL DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
