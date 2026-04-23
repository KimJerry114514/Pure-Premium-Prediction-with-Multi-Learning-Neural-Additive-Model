# =========================================================
# GLM Frequency-Severity Modeling with 6-Fold CV
# File: r_models/glm/glm.R
# =========================================================

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(purrr)
})

# -----------------------------
# 1. 路径设置
# -----------------------------
get_project_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- "--file="
  script_path <- sub(file_arg, "", cmd_args[grep(file_arg, cmd_args)])
  if (length(script_path) == 0) {
    return(normalizePath(getwd(), winslash = "/", mustWork = FALSE))
  }
  normalizePath(file.path(dirname(script_path[1]), ".."), winslash = "/", mustWork = FALSE)
}

project_root <- get_project_root()

data_path <- file.path(project_root, "data", "processed", "freMTPL2_prepared.csv")
output_dir <- file.path(project_root, "r_models", "outputs")
model_dir  <- file.path(project_root, "r_models", "glm")

if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)
if (!dir.exists(model_dir)) dir.create(model_dir, recursive = TRUE)

# -----------------------------
# 2. 读取数据
# -----------------------------
df <- read_csv(data_path, show_col_types = FALSE)

# -----------------------------
# 3. 变量类型处理
# -----------------------------
cat_vars <- c("Area", "VehPower", "VehBrand", "Region", "VehGas", "VehAge", "DrivAge")

for (v in cat_vars) { df[[v]] <- as.factor(df[[v]])}

# frac 作为 fold 标识
df$frac <- as.integer(df$frac)

# 若 Pure Premium 还没建，这里补一下
if (!"PurePremium" %in% colnames(df)) {
  df <- df %>%
    mutate(PurePremium = TotalClaimAmount / Exposure)
}

# -----------------------------
# 4. 公式设置
# -----------------------------
freq_formula <- ClaimNb ~ Area + VehPower + VehBrand + Region + VehGas + 
  VehAge + DrivAge + BonusMalus + Density + offset(log(Exposure))

sev_formula <- Severity ~ Area + VehPower + VehBrand + Region + VehGas +
  VehAge + DrivAge + BonusMalus + Density

# -----------------------------
# 5. 评价函数（与 GBM/NAM/论文原版一致，用 mean deviance）
# -----------------------------
rmse <- function(y, yhat) {
  sqrt(mean((y - yhat)^2, na.rm = TRUE))
}

mae <- function(y, yhat) {
  mean(abs(y - yhat), na.rm = TRUE)
}

# Poisson deviance（均值，与 GBM/NAM 同口径）
dev_poiss <- function(ytrue, yhat) {
  -2 * mean(dpois(ytrue, yhat, log = TRUE) - dpois(ytrue, ytrue, log = TRUE), na.rm = TRUE)
}

# Gamma deviance（均值，与 GBM/NAM 同口径）
dev_gamma <- function(ytrue, yhat, wcase) {
  -2 * mean(wcase * (log(ytrue/yhat) - (ytrue - yhat)/yhat), na.rm = TRUE)
}

# -----------------------------
# 6. 6-fold CV
# -----------------------------
all_preds <- list()
cv_metrics <- list()

for (fold in 1:6) {
  cat("====================================\n")
  cat("Running fold:", fold, "\n")
  cat("====================================\n")
  
  train_df <- df %>% filter(frac != fold)
  test_df  <- df %>% filter(frac == fold)
  
  # ---- 频率模型：Poisson GLM ----
  glm_freq <- glm(
    formula = freq_formula,
    data = train_df,
    family = poisson(link = "log")
  )
  
  # 预测的是 E[N|X] = Exposure * lambda(x)
  pred_count <- predict(glm_freq, newdata = test_df, type = "response")
  pred_freq  <- pred_count / test_df$Exposure
  
  # ---- 强度模型：Gamma GLM ----
  train_sev <- train_df %>% filter(ClaimNb > 0, !is.na(Severity))
  
  glm_sev <- glm(
    formula = sev_formula,
    data = train_sev,
    family = Gamma(link = "log"),
    weights = ClaimNb
  )
  
  # 对 test fold 全部样本都给出强度预测，后续与频率相乘
  pred_sev <- predict(glm_sev, newdata = test_df, type = "response")
  
  # ---- 纯保费预测 ----
  pred_pp <- pred_freq * pred_sev
  
  # ---- 保存当前 fold 预测 ----
  fold_pred <- test_df %>%
    transmute(
      IDpol,
      frac,
      ClaimNb,
      Exposure,
      TotalClaimAmount,
      Severity,
      PurePremium,
      pred_count_glm = pred_count,
      pred_freq_glm  = pred_freq,
      pred_sev_glm   = pred_sev,
      pred_pp_glm    = pred_pp,
      model = "GLM"
    )
  
  all_preds[[fold]] <- fold_pred
  
  # ---- 指标计算（与 GBM/NAM 同口径）----
  # 1) Frequency: NLL 用 mean Poisson deviance，RMSE/MAE 用年化频率 (count/Exposure)
  freq_nll  <- dev_poiss(test_df$ClaimNb, pred_count)
  freq_true <- test_df$ClaimNb / test_df$Exposure
  freq_rmse <- rmse(freq_true, pred_freq)
  freq_mae  <- mae(freq_true, pred_freq)
  
  # 2) Severity: 仅在 ClaimNb > 0 上评估，NLL 用 mean Gamma deviance
  sev_eval <- fold_pred %>% filter(ClaimNb > 0, !is.na(Severity))
  
  sev_rmse <- rmse(sev_eval$Severity, sev_eval$pred_sev_glm)
  sev_mae  <- mae(sev_eval$Severity, sev_eval$pred_sev_glm)
  sev_nll  <- dev_gamma(
    ytrue = sev_eval$Severity,
    yhat  = sev_eval$pred_sev_glm,
    wcase = sev_eval$ClaimNb
  )
  
  # 3) Pure Premium
  pp_rmse <- rmse(fold_pred$PurePremium, fold_pred$pred_pp_glm)
  pp_mae  <- mae(fold_pred$PurePremium, fold_pred$pred_pp_glm)
  
  cv_metrics[[fold]] <- tibble(
    fold = fold,
    freq_rmse = freq_rmse,
    freq_mae  = freq_mae,
    freq_nll  = freq_nll,
    sev_rmse  = sev_rmse,
    sev_mae   = sev_mae,
    sev_nll   = sev_nll,
    pp_rmse   = pp_rmse,
    pp_mae    = pp_mae
  )
}

# -----------------------------
# 7. 汇总结果
# -----------------------------
preds_oof <- bind_rows(all_preds)
metrics_df <- bind_rows(cv_metrics)

metrics_summary <- metrics_df %>%
  summarise(
    freq_rmse_mean = mean(freq_rmse, na.rm = TRUE),
    freq_mae_mean  = mean(freq_mae, na.rm = TRUE),
    freq_nll_mean  = mean(freq_nll, na.rm = TRUE),
    sev_rmse_mean  = mean(sev_rmse, na.rm = TRUE),
    sev_mae_mean   = mean(sev_mae, na.rm = TRUE),
    sev_nll_mean   = mean(sev_nll, na.rm = TRUE),
    pp_rmse_mean   = mean(pp_rmse, na.rm = TRUE),
    pp_mae_mean    = mean(pp_mae, na.rm = TRUE)
  )

print(metrics_df)
print(metrics_summary)

# -----------------------------
# 8. 导出 CV 结果
# -----------------------------
write_csv(preds_oof, file.path(output_dir, "glm_oof_preds.csv"))  #GLM 模型在交叉验证过程中的 Out-of-Fold（OOF）预测结果
write_csv(metrics_df, file.path(output_dir, "glm_cv_metrics_by_fold.csv")) #每个交叉验证折叠的 性能指标
write_csv(metrics_summary, file.path(output_dir, "glm_cv_metrics_summary.csv")) #交叉验证 所有折叠的汇总结果

# -----------------------------
# 9. 用全数据训练最终模型
# -----------------------------
glm_freq_final <- glm(
  formula = freq_formula,
  data = df,
  family = poisson(link = "log")
)

glm_sev_final <- glm(
  formula = sev_formula,
  data = df %>% filter(ClaimNb > 0, !is.na(Severity)),
  family = Gamma(link = "log"),
  weights = ClaimNb
)

saveRDS(glm_freq_final, file.path(model_dir, "glm_freq_final.rds"))
saveRDS(glm_sev_final, file.path(model_dir, "glm_sev_final.rds"))

capture.output(summary(glm_freq_final), file = file.path(model_dir, "glm_freq_summary.txt"))
capture.output(summary(glm_sev_final), file = file.path(model_dir, "glm_sev_summary.txt"))

cat("====================================\n")
cat("GLM 6-fold CV 完成！\n")
cat("OOF预测文件: r_models/outputs/glm_oof_preds.csv\n")
cat("按fold指标: r_models/outputs/glm_cv_metrics_by_fold.csv\n")
cat("平均指标:   r_models/outputs/glm_cv_metrics_summary.csv\n")
cat("最终模型:   r_models/glm/glm_freq_final.rds, glm_sev_final.rds\n")
cat("====================================\n")

#数据可视化

library(ggplot2)

# 1) 频率拟合曲线 (Frequency)
# 使用 preds_oof，因为它包含了所有 fold 的预测值
ggplot(preds_oof, aes(x = ClaimNb, y = pred_count_glm)) +
  geom_jitter(alpha = 0.1, size = 0.5, width = 0.2) +  # 使用抖动点，因为 ClaimNb 是离散的
  geom_abline(slope = 1, intercept = 0, color = "red", linewidth = 1) +
  labs(title = "Fitting Curve for Frequency (OOF Predictions)", 
       x = "Actual Claim Count", 
       y = "Predicted Claim Count") +
  theme_minimal()

# 2) 强度拟合曲线 (Severity)
# 强度只针对出险样本 (ClaimNb > 0)
sev_plot_data <- preds_oof %>% filter(ClaimNb > 0)

ggplot(sev_plot_data, aes(x = Severity, y = pred_sev_glm)) +
  geom_point(alpha = 0.3, size = 0.8) +
  geom_abline(slope = 1, intercept = 0, color = "red", linewidth = 1) +
  scale_x_log10() + scale_y_log10() + # 强度数据通常长尾，建议用对数坐标轴
  labs(title = "Fitting Curve for Severity (Log-Log Scale)", 
       x = "Actual Severity (Log)", 
       y = "Predicted Severity (Log)") +
  theme_minimal()

# 3) 纯保费拟合曲线 (Pure Premium)
# 纯保费通常对比的是 TotalClaimAmount vs (pred_pp_glm * Exposure)
ggplot(preds_oof, aes(x = TotalClaimAmount, y = pred_pp_glm * Exposure)) +
  geom_point(alpha = 0.2, size = 0.5) +
  geom_abline(slope = 1, intercept = 0, color = "red") +
  scale_x_log10() + scale_y_log10() +
  labs(title = "Fitting Curve for Pure Premium (Total Amount)", 
       x = "Actual Total Claim Amount", 
       y = "Predicted Total Claim Amount") +
  theme_minimal()

