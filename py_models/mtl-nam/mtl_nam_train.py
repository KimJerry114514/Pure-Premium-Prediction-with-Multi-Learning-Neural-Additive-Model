"""Train MTL-NAM — joint frequency + severity training.

6-fold cross-validation. Both tasks trained simultaneously
with a weighted joint loss: α · L_freq + (1-α) · L_sev.

Usage:
    python -m py_models.mtl-nam.mtl_nam_train
    python -m py_models.mtl-nam.mtl_nam_train --alpha 0.5 --lr 1e-3
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from importlib import import_module
_pkg = import_module("py_models.mtl-nam.mtl_nam_model")
MTLNAM = _pkg.MTLNAM

_ds = import_module("py_models.mtl-nam.dataset")
load_data = _ds.load_data
build_fold_datasets = _ds.build_fold_datasets
CONTINUOUS_FEATURES = _ds.CONTINUOUS_FEATURES
CATEGORICAL_FEATURES = _ds.CATEGORICAL_FEATURES

_loss = import_module("py_models.mtl-nam.losses")
joint_loss = _loss.joint_loss
output_penalty = _loss.output_penalty
l2_penalty = _loss.l2_penalty
compute_metrics_freq = _loss.compute_metrics_freq
compute_metrics_sev = _loss.compute_metrics_sev

_cfg = import_module("py_models.mtl-nam.config")
MTLNAMConfig = _cfg.MTLNAMConfig


def parse_args():
    p = argparse.ArgumentParser(description="MTL-NAM Joint Training")
    p.add_argument("--cfg", type=str, default=None,
                   help="Path to JSON config file")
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
    return cfg


# ── Training loop for one fold ──────────────────────────────────────────────

def train_one_fold(fold: int, df: pd.DataFrame, cfg: MTLNAMConfig) -> dict:
    """Train MTL-NAM jointly on freq + sev for one CV fold."""
    device = cfg.device
    print(f"\n{'='*60}")
    print(f"  Fold {fold}/6  —  MTL-NAM joint training  (α={cfg.alpha})")
    print(f"{'='*60}")

    train_loader, test_loader, encoder = build_fold_datasets(
        df, fold=fold, batch_size=cfg.batch_size)

    model = MTLNAM(
        num_continuous=len(CONTINUOUS_FEATURES),
        cat_cardinalities=encoder.cat_cardinalities,
        hidden_size=cfg.hidden_size,
        embed_dim=cfg.embed_dim,
        dropout=cfg.dropout,
    ).to(device)

    # Initialise task-specific biases for faster convergence
    train_fold = df[df["frac"] != fold]
    with torch.no_grad():
        model.bias_freq.fill_(float(np.log((train_fold["ClaimNb"] / train_fold["Exposure"]).mean())))
        sev_mean = train_fold[train_fold["ClaimNb"] > 0]["Severity"].mean()
        model.bias_sev.fill_(float(np.log(sev_mean)))

    optimizer = Adam(model.parameters(), lr=cfg.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=cfg.lr_decay)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, cfg.num_epochs + 1):
        # ── train ──
        model.train()
        train_losses = []
        for x_cont, x_cat, claim_nb, exposure, severity, has_claim in train_loader:
            x_cont = x_cont.to(device)
            x_cat = x_cat.to(device)
            claim_nb = claim_nb.to(device)
            exposure = exposure.to(device)
            severity = severity.to(device)
            has_claim = has_claim.to(device)

            eta_freq, eta_sev, shape_out = model(x_cont, x_cat)
            loss, _, _ = joint_loss(eta_freq, eta_sev,
                                    claim_nb, exposure, severity, has_claim,
                                    alpha=cfg.alpha)

            if cfg.output_reg > 0:
                loss = loss + cfg.output_reg * output_penalty(shape_out)
            if cfg.l2_reg > 0:
                loss = loss + cfg.l2_reg * l2_penalty(model)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        # ── evaluate on test fold ──
        model.eval()
        all_eta_f, all_eta_s = [], []
        all_cn, all_exp, all_sev, all_hc = [], [], [], []
        with torch.no_grad():
            for x_cont, x_cat, claim_nb, exposure, severity, has_claim in test_loader:
                x_cont = x_cont.to(device)
                x_cat = x_cat.to(device)
                eta_f, eta_s, _ = model(x_cont, x_cat)
                all_eta_f.append(eta_f.cpu())
                all_eta_s.append(eta_s.cpu())
                all_cn.append(claim_nb)
                all_exp.append(exposure)
                all_sev.append(severity)
                all_hc.append(has_claim)

        all_eta_f = torch.cat(all_eta_f)
        all_eta_s = torch.cat(all_eta_s)
        all_cn = torch.cat(all_cn)
        all_exp = torch.cat(all_exp)
        all_sev = torch.cat(all_sev)
        all_hc = torch.cat(all_hc)

        freq_m = compute_metrics_freq(all_eta_f, all_cn, all_exp)
        sev_m = compute_metrics_sev(all_eta_s, all_sev, all_hc)

        # Joint validation loss for early stopping
        val_loss = cfg.alpha * freq_m["nll"] + (1.0 - cfg.alpha) * sev_m["nll"]

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}  train_loss={np.mean(train_losses):.4f}  "
                  f"val_freq: NLL={freq_m['nll']:.4f} RMSE={freq_m['rmse']:.4f} MAE={freq_m['mae']:.4f}  "
                  f"val_sev: NLL={sev_m['nll']:.4f} RMSE={sev_m['rmse']:.4f} MAE={sev_m['mae']:.4f}  "
                  f"val_joint={val_loss:.4f}")

        # ── early stopping ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if cfg.patience > 0 and patience_counter >= cfg.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Restore best model and collect test predictions
    model.load_state_dict(best_state)
    model.eval()
    all_eta_f, all_eta_s = [], []
    with torch.no_grad():
        for x_cont, x_cat, claim_nb, exposure, severity, has_claim in test_loader:
            x_cont = x_cont.to(device)
            x_cat = x_cat.to(device)
            eta_f, eta_s, _ = model(x_cont, x_cat)
            all_eta_f.append(eta_f.cpu())
            all_eta_s.append(eta_s.cpu())
    all_eta_f = torch.cat(all_eta_f)
    all_eta_s = torch.cat(all_eta_s)

    test_df = df[df["frac"] == fold].reset_index(drop=True)
    freq_pred = torch.exp(all_eta_f).numpy()
    sev_pred = torch.exp(all_eta_s).numpy()

    # Final metrics
    final_freq_m = compute_metrics_freq(
        all_eta_f,
        torch.tensor(test_df["ClaimNb"].values, dtype=torch.float32),
        torch.tensor(test_df["Exposure"].values, dtype=torch.float32))

    has_claim_test = (test_df["ClaimNb"].values > 0).astype(np.float32)
    final_sev_m = compute_metrics_sev(
        all_eta_s,
        torch.tensor(test_df["Severity"].values, dtype=torch.float32),
        torch.tensor(has_claim_test))

    print(f"  Fold {fold} final — "
          f"Freq NLL={final_freq_m['nll']:.4f}  RMSE={final_freq_m['rmse']:.4f}  MAE={final_freq_m['mae']:.4f}  "
          f"Sev NLL={final_sev_m['nll']:.4f}  RMSE={final_sev_m['rmse']:.4f}  MAE={final_sev_m['mae']:.4f}")

    return {
        "fold": fold,
        "model": model,
        "encoder": encoder,
        "test_idx": test_df["IDpol"].values,
        "freq_pred": freq_pred,
        "sev_pred": sev_pred,
        "freq_metrics": final_freq_m,
        "sev_metrics": final_sev_m,
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg = build_config(args)

    if cfg.device == "auto":
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {cfg.device}")

    df = load_data(cfg.data_path)
    n_claims = (df["ClaimNb"] > 0).sum()
    print(f"Data loaded: {len(df)} rows, {n_claims} with claims")

    os.makedirs(cfg.output_dir, exist_ok=True)
    cfg.save(os.path.join(cfg.output_dir, "mtl_nam_config.json"))

    t0 = time.time()

    fold_results = []
    for fold in range(1, 7):
        res = train_one_fold(fold, df, cfg)
        fold_results.append(res)

    # ── Aggregate OOF predictions ──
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

    # ── Metrics summary ──
    freq_metrics = pd.DataFrame([{"fold": r["fold"], **r["freq_metrics"]} for r in fold_results])
    sev_metrics = pd.DataFrame([{"fold": r["fold"], **r["sev_metrics"]} for r in fold_results])

    freq_mean = freq_metrics.drop(columns="fold").mean()
    sev_mean = sev_metrics.drop(columns="fold").mean()

    print(f"\n{'='*60}")
    print(f"  MTL-NAM — 6-fold CV average  (α={cfg.alpha})")
    print(f"  Freq:  NLL={freq_mean['nll']:.4f}  RMSE={freq_mean['rmse']:.4f}  MAE={freq_mean['mae']:.4f}")
    print(f"  Sev:   NLL={sev_mean['nll']:.4f}  RMSE={sev_mean['rmse']:.4f}  MAE={sev_mean['mae']:.4f}")
    print(f"  Time = {time.time()-t0:.1f}s")
    print(f"{'='*60}")

    freq_metrics.to_csv(os.path.join(cfg.output_dir, "mtl_nam_freq_cv_metrics.csv"), index=False)
    sev_metrics.to_csv(os.path.join(cfg.output_dir, "mtl_nam_sev_cv_metrics.csv"), index=False)

    # Save last fold model
    torch.save(fold_results[-1]["model"].state_dict(),
               os.path.join(cfg.output_dir, "mtl_nam_model_fold6.pt"))


if __name__ == "__main__":
    main()
