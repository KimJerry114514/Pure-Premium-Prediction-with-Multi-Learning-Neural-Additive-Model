"""Train NAM baseline — Severity task.

6-fold cross-validation.  Only policies with ClaimNb > 0 are used.
Gamma deviance loss, log-link.

Usage:
    python -m py_models.nam.nam_train_sev                    # default config
    python -m py_models.nam.nam_train_sev --lr 5e-4          # override via CLI
    python -m py_models.nam.nam_train_sev --cfg config.json  # load from file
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

from py_models.nam.nam_model import NAM
from py_models.nam.dataset import (
    load_data, build_fold_datasets,
    CONTINUOUS_FEATURES, CATEGORICAL_FEATURES,
)
from py_models.nam.losses import (
    gamma_nll, output_penalty, l2_penalty,
    compute_metrics_sev,
)
from py_models.nam.config import NAMConfig


def parse_args():
    p = argparse.ArgumentParser(description="NAM Severity Training")
    p.add_argument("--cfg", type=str, default=None,
                   help="Path to JSON config file (overrides defaults)")
    for fld, info in NAMConfig.__dataclass_fields__.items():
        tp = info.type
        if tp is bool:
            p.add_argument(f"--{fld}", type=lambda v: v.lower() in ("1", "true", "yes"),
                           default=None)
        elif tp is int:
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
    return cfg


def train_one_fold(fold: int, df: pd.DataFrame, cfg: NAMConfig) -> dict:
    device = cfg.device
    print(f"\n{'='*60}")
    print(f"  Fold {fold}/6  —  Severity task")
    print(f"{'='*60}")

    train_loader, test_loader, encoder = build_fold_datasets(
        df, fold=fold, batch_size=cfg.batch_size, task="sev")

    model = NAM(
        num_continuous=len(CONTINUOUS_FEATURES),
        cat_cardinalities=encoder.cat_cardinalities,
        hidden_size=cfg.hidden_size,
        embed_dim=cfg.embed_dim,
        dropout=cfg.dropout,
    ).to(device)

    # Initialise bias to log(mean(Severity)) so that exp(bias) ≈ mean severity
    train_sev = df[(df["frac"] != fold) & (df["ClaimNb"] > 0)]["Severity"]
    with torch.no_grad():
        model.bias.fill_(float(np.log(train_sev.mean())))

    optimizer = Adam(model.parameters(), lr=cfg.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=cfg.lr_decay)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        train_losses = []
        for x_cont, x_cat, y in train_loader:
            x_cont, x_cat, y = x_cont.to(device), x_cat.to(device), y.to(device)

            eta, shape_out = model(x_cont, x_cat)
            loss = gamma_nll(eta, y)

            if cfg.output_reg > 0:
                loss = loss + cfg.output_reg * output_penalty(shape_out)
            if cfg.l2_reg > 0:
                loss = loss + cfg.l2_reg * l2_penalty(model)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        # ── evaluate ──
        model.eval()
        all_eta, all_y = [], []
        with torch.no_grad():
            for x_cont, x_cat, y in test_loader:
                x_cont, x_cat = x_cont.to(device), x_cat.to(device)
                eta, _ = model(x_cont, x_cat)
                all_eta.append(eta.cpu())
                all_y.append(y)

        all_eta = torch.cat(all_eta)
        all_y = torch.cat(all_y)
        metrics = compute_metrics_sev(all_eta, all_y)
        val_loss = metrics["nll"]

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}  train_loss={np.mean(train_losses):.4f}  "
                  f"val_nll={metrics['nll']:.4f}  val_rmse={metrics['rmse']:.4f}  "
                  f"val_mae={metrics['mae']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if cfg.patience > 0 and patience_counter >= cfg.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Restore best & collect predictions
    model.load_state_dict(best_state)
    model.eval()
    all_eta = []
    with torch.no_grad():
        for x_cont, x_cat, y in test_loader:
            x_cont, x_cat = x_cont.to(device), x_cat.to(device)
            eta, _ = model(x_cont, x_cat)
            all_eta.append(eta.cpu())
    all_eta = torch.cat(all_eta)

    # Only severity-eligible rows in test fold
    test_fold_df = df[df["frac"] == fold].reset_index(drop=True)
    sev_mask = test_fold_df["ClaimNb"] > 0
    test_sev_df = test_fold_df[sev_mask].reset_index(drop=True)

    sev_pred = torch.exp(all_eta).numpy()

    final_metrics = compute_metrics_sev(
        all_eta, torch.tensor(test_sev_df["Severity"].values, dtype=torch.float32))
    print(f"  Fold {fold} final — NLL={final_metrics['nll']:.4f}  "
          f"RMSE={final_metrics['rmse']:.4f}  MAE={final_metrics['mae']:.4f}")

    return {
        "fold": fold,
        "model": model,
        "encoder": encoder,
        "test_idx": test_sev_df["IDpol"].values,
        "sev_pred": sev_pred,
        "metrics": final_metrics,
    }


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
    cfg.save(os.path.join(cfg.output_dir, "nam_sev_config.json"))

    t0 = time.time()

    fold_results = []
    for fold in range(1, 7):
        res = train_one_fold(fold, df, cfg)
        fold_results.append(res)

    # ── Aggregate OOF predictions ──
    oof = pd.DataFrame({
        "IDpol": np.concatenate([r["test_idx"] for r in fold_results]),
        "sev_pred_nam": np.concatenate([r["sev_pred"] for r in fold_results]),
    })
    oof = oof.sort_values("IDpol").reset_index(drop=True)
    oof.to_csv(os.path.join(cfg.output_dir, "nam_sev_oof_preds.csv"), index=False)

    # ── Metrics summary ──
    metrics_rows = [{"fold": r["fold"], **r["metrics"]} for r in fold_results]
    metrics_df = pd.DataFrame(metrics_rows)
    mean_row = metrics_df.drop(columns="fold").mean()
    print(f"\n{'='*60}")
    print(f"  NAM Severity — 6-fold CV average")
    print(f"  NLL  = {mean_row['nll']:.4f}")
    print(f"  RMSE = {mean_row['rmse']:.4f}")
    print(f"  MAE  = {mean_row['mae']:.4f}")
    print(f"  Time = {time.time()-t0:.1f}s")
    print(f"{'='*60}")

    metrics_df.to_csv(os.path.join(cfg.output_dir, "nam_sev_cv_metrics.csv"), index=False)
    torch.save(fold_results[-1]["model"].state_dict(),
               os.path.join(cfg.output_dir, "nam_sev_model_fold6.pt"))


if __name__ == "__main__":
    main()
