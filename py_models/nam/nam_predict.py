"""Combine frequency and severity OOF predictions → pure premium.

Reads:
  py_models/outputs/nam_freq_oof_preds.csv   (IDpol, freq_pred_nam)
  py_models/outputs/nam_sev_oof_preds.csv    (IDpol, sev_pred_nam)

Produces:
  py_models/outputs/nam_preds.csv            (IDpol, freq_pred, sev_pred, pp_pred)

Usage:
    python -m py_models.nam.nam_predict
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    output_dir = "py_models/outputs_nam"

    freq_df = pd.read_csv(os.path.join(output_dir, "nam_freq_oof_preds.csv"))
    sev_df = pd.read_csv(os.path.join(output_dir, "nam_sev_oof_preds.csv"))

    # Load full data to get all IDpol and the actual severity mean for non-claim policies
    data_path = "data/processed/freMTPL2_prepared.csv"
    full_df = pd.read_csv(data_path)[["IDpol", "ClaimNb", "Exposure", "Frequency", "Severity"]]

    # Merge frequency predictions (available for all policies)
    result = full_df.merge(freq_df, on="IDpol", how="left")

    # For severity: only claimed policies have OOF predictions
    # For non-claimed policies, we can use the overall severity mean as a plug-in
    result = result.merge(sev_df, on="IDpol", how="left")

    # Fill missing severity predictions with overall mean of predicted severities
    sev_mean = sev_df["sev_pred_nam"].mean()
    result["sev_pred_nam"] = result["sev_pred_nam"].fillna(sev_mean)

    # Pure premium = freq_pred * sev_pred
    result["pp_pred_nam"] = result["freq_pred_nam"] * result["sev_pred_nam"]

    out_cols = ["IDpol", "freq_pred_nam", "sev_pred_nam", "pp_pred_nam"]
    result[out_cols].to_csv(os.path.join(output_dir, "nam_preds.csv"), index=False)

    print(f"NAM predictions saved: {len(result)} rows")
    print(f"  freq_pred mean = {result['freq_pred_nam'].mean():.4f}")
    print(f"  sev_pred  mean = {result['sev_pred_nam'].mean():.2f}")
    print(f"  pp_pred   mean = {result['pp_pred_nam'].mean():.2f}")


if __name__ == "__main__":
    main()
