"""Combine MTL-NAM OOF predictions → pure premium.

Reads:
  py_models/outputs_mtl-nam/mtl_nam_freq_oof_preds.csv  (IDpol, freq_pred_mtl)
  py_models/outputs_mtl-nam/mtl_nam_sev_oof_preds.csv   (IDpol, sev_pred_mtl)

Produces:
  py_models/outputs_mtl-nam/mtl_nam_preds.csv           (IDpol, freq_pred_mtl, sev_pred_mtl, pp_pred_mtl)

Usage:
    python -m py_models.mtl-nam.mtl_nam_predict
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    output_dir = "py_models/outputs_mtl-nam"

    freq_df = pd.read_csv(os.path.join(output_dir, "mtl_nam_freq_oof_preds.csv"))
    sev_df = pd.read_csv(os.path.join(output_dir, "mtl_nam_sev_oof_preds.csv"))

    # Merge — both freq and sev have predictions for all policies in MTL-NAM
    result = freq_df.merge(sev_df, on="IDpol", how="left")

    # Pure premium = freq_pred * sev_pred
    result["pp_pred_mtl"] = result["freq_pred_mtl"] * result["sev_pred_mtl"]

    out_cols = ["IDpol", "freq_pred_mtl", "sev_pred_mtl", "pp_pred_mtl"]
    result[out_cols].to_csv(os.path.join(output_dir, "mtl_nam_preds.csv"), index=False)

    print(f"MTL-NAM predictions saved: {len(result)} rows")
    print(f"  freq_pred mean = {result['freq_pred_mtl'].mean():.4f}")
    print(f"  sev_pred  mean = {result['sev_pred_mtl'].mean():.2f}")
    print(f"  pp_pred   mean = {result['pp_pred_mtl'].mean():.2f}")


if __name__ == "__main__":
    main()
