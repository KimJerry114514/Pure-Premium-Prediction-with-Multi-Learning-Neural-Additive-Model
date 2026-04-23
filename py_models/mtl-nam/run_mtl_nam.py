"""MTL-NAM — one-command pipeline.

Joint training of freq & sev, computes pure premium, then generates visualisations.

Usage (from project root):
    # 1. Train + predict + visualise (default hyper-parameters)
    python -m py_models.mtl-nam.run_mtl_nam

    # 2. Override hyper-parameters
    python -m py_models.mtl-nam.run_mtl_nam --alpha 0.5 --lr 5e-4 --num_epochs 200

    # 3. Skip SHAP (faster)
    python -m py_models.mtl-nam.run_mtl_nam --no_shap

    # 4. Skip training (visualise only)
    python -m py_models.mtl-nam.run_mtl_nam --skip_train

Steps:
    1) Joint training of freq + sev  (6-fold CV)
    2) Combine predictions → pure premium
    3) Visualise shape functions + SHAP
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from importlib import import_module
_cfg = import_module("py_models.mtl-nam.config")
MTLNAMConfig = _cfg.MTLNAMConfig


def parse_args():
    p = argparse.ArgumentParser(
        description="MTL-NAM: train → predict → visualise")
    p.add_argument("--cfg", type=str, default=None,
                   help="JSON config path")
    p.add_argument("--no_shap", action="store_true",
                   help="Skip SHAP computation")
    p.add_argument("--skip_train", action="store_true",
                   help="Skip training, only predict + visualise")
    # Config field overrides
    for fld, info in MTLNAMConfig.__dataclass_fields__.items():
        tp = info.type
        if tp is int:
            p.add_argument(f"--{fld}", type=int, default=None)
        elif tp is float:
            p.add_argument(f"--{fld}", type=float, default=None)
        elif tp is str:
            p.add_argument(f"--{fld}", type=str, default=None)
    return p.parse_args()


def build_config(args) -> MTLNAMConfig:
    if args.cfg:
        cfg = MTLNAMConfig.load(args.cfg)
    else:
        cfg = MTLNAMConfig()
    for fld in MTLNAMConfig.__dataclass_fields__:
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
    cfg.save(os.path.join(cfg.output_dir, "mtl_nam_run_config.json"))

    if not args.skip_train:
        # ── Step 1: Joint training ──
        print("\n" + "=" * 70)
        print("  STEP 1 / 3 :  Training MTL-NAM — Joint Freq + Sev")
        print("=" * 70)
        _train = import_module("py_models.mtl-nam.mtl_nam_train")
        _ds = import_module("py_models.mtl-nam.dataset")
        import numpy as np, pandas as pd, torch, time

        df = _ds.load_data(cfg.data_path)
        print(f"Data: {len(df)} rows, {(df['ClaimNb'] > 0).sum()} with claims")

        t0 = time.time()
        fold_results = []
        for fold in range(1, 7):
            res = _train.train_one_fold(fold, df, cfg)
            fold_results.append(res)

        # Save OOF predictions
        oof_freq = pd.DataFrame({
            "IDpol": np.concatenate([r["test_idx"] for r in fold_results]),
            "freq_pred_mtl": np.concatenate([r["freq_pred"] for r in fold_results]),
        }).sort_values("IDpol").reset_index(drop=True)
        oof_freq.to_csv(os.path.join(cfg.output_dir, "mtl_nam_freq_oof_preds.csv"), index=False)

        oof_sev = pd.DataFrame({
            "IDpol": np.concatenate([r["test_idx"] for r in fold_results]),
            "sev_pred_mtl": np.concatenate([r["sev_pred"] for r in fold_results]),
        }).sort_values("IDpol").reset_index(drop=True)
        oof_sev.to_csv(os.path.join(cfg.output_dir, "mtl_nam_sev_oof_preds.csv"), index=False)

        # Metrics
        freq_metrics = pd.DataFrame([{"fold": r["fold"], **r["freq_metrics"]} for r in fold_results])
        sev_metrics = pd.DataFrame([{"fold": r["fold"], **r["sev_metrics"]} for r in fold_results])

        freq_mean = freq_metrics.drop(columns="fold").mean()
        sev_mean = sev_metrics.drop(columns="fold").mean()

        freq_metrics.to_csv(os.path.join(cfg.output_dir, "mtl_nam_freq_cv_metrics.csv"), index=False)
        sev_metrics.to_csv(os.path.join(cfg.output_dir, "mtl_nam_sev_cv_metrics.csv"), index=False)

        torch.save(fold_results[-1]["model"].state_dict(),
                   os.path.join(cfg.output_dir, "mtl_nam_model_fold6.pt"))

        print(f"\n  Freq 6-fold avg — NLL={freq_mean['nll']:.4f}  "
              f"RMSE={freq_mean['rmse']:.4f}  MAE={freq_mean['mae']:.4f}")
        print(f"  Sev  6-fold avg — NLL={sev_mean['nll']:.4f}  "
              f"RMSE={sev_mean['rmse']:.4f}  MAE={sev_mean['mae']:.4f}")
        print(f"  ({time.time()-t0:.0f}s)")

    # ── Step 2: Combine pure premium ──
    print("\n" + "=" * 70)
    print("  STEP 2 / 3 :  Computing pure premium")
    print("=" * 70)
    _pred = import_module("py_models.mtl-nam.mtl_nam_predict")
    _pred.main()

    # ── Step 3: Visualisation ──
    print("\n" + "=" * 70)
    print("  STEP 3 / 3 :  Visualisation")
    print("=" * 70)
    _vis = import_module("py_models.mtl-nam.visualise")
    _model_mod = import_module("py_models.mtl-nam.mtl_nam_model")
    _ds2 = import_module("py_models.mtl-nam.dataset")
    import torch

    df = _ds2.load_data(cfg.data_path)
    fig_dir = os.path.join(cfg.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    encoder = _vis._prepare_encoder(df, fold=6)
    model = _model_mod.MTLNAM(
        num_continuous=len(_ds2.CONTINUOUS_FEATURES),
        cat_cardinalities=encoder.cat_cardinalities,
        hidden_size=cfg.hidden_size,
        embed_dim=cfg.embed_dim,
    )
    model_path = os.path.join(cfg.output_dir, "mtl_nam_model_fold6.pt")
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    for task, task_label in [("freq", "Frequency"), ("sev", "Severity")]:
        print(f"\n  --- {task_label} ---")
        _vis.plot_all_shapes(model, encoder, df, fig_dir, task, task_label)

        imp = _vis.compute_feature_importance(model, encoder, df, fold=6, task=task)
        print(imp.to_string(index=False))
        _vis.plot_feature_importance(imp, fig_dir, task_label)

        if not args.no_shap:
            sv, X_exp, fnames = _vis.compute_shap_values(
                model, encoder, df, fold=6, task=task)
            _vis.plot_shap_dependence(sv, X_exp, fnames, fig_dir, task_label)

    print("\n" + "=" * 70)
    print("  ALL DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
