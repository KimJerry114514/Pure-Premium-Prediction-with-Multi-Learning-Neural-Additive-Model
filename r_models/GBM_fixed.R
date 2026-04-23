# ----- GBM 固定参数版 (跳过调优，直接跑 6-fold OOS) -----
#
# 使用固定超参数:
#   Frequency:  T=1000, d=3
#   Severity:   T=1000, d=3
#   shrinkage=0.01, bag.fraction=0.75
#
# 用途: 快速验证 pipeline 是否工作，产出 OOF 预测和指标
# 完整调参版本见 GBM.R

# ----- SETUP -----
used_packages <- c("sp", "ggplot2", "tidyverse", "progress", "gbm")
suppressMessages(lapply(used_packages, function(x) {
  if (!require(x, character.only = TRUE)) {
    install.packages(x)
    library(x, character.only = TRUE)
  }
}))

## ----- Paths -----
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
model_dir  <- file.path(project_root, "r_models", "gbm")
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)
if (!dir.exists(model_dir))  dir.create(model_dir, recursive = TRUE)

## ----- Read data -----
df <- read_csv(data_path, show_col_types = FALSE)
char_cols <- sapply(df, is.character)
df[char_cols] <- lapply(df[char_cols], as.factor)

feat_FR <- c("VehPower", "VehAge", "DrivAge", "BonusMalus",
             "VehBrand", "VehGas", "Area", "Density", "Region")

## ----- Fixed hyper-parameters -----
FREQ_T <- 1000   # number of trees
FREQ_D <- 3      # interaction depth
SEV_T  <- 1000
SEV_D  <- 3

cat(sprintf("Fixed parameters — Freq: T=%d d=%d | Sev: T=%d d=%d\n",
            FREQ_T, FREQ_D, SEV_T, SEV_D))

## ----- Metric functions -----
predict_model.gbm <- function(object, newdata) {
  predict(object, newdata, n.trees = object$n.trees, type = 'response')
}

dev_poiss <- function(ytrue, yhat) {
  -2 * mean(dpois(ytrue, yhat, log = TRUE) - dpois(ytrue, ytrue, log = TRUE), na.rm = TRUE)
}

dev_gamma <- function(ytrue, yhat, wcase) {
  -2 * mean(wcase * (log(ytrue/yhat) - (ytrue - yhat)/yhat), na.rm = TRUE)
}

## ----- Full evaluation metrics (NLL, RMSE, MAE) -----
eval_freq <- function(data_test) {
  ytrue <- data_test$ClaimNb
  yhat  <- data_test$prediction
  exposure <- data_test$Exposure
  nll  <- dev_poiss(ytrue, yhat)
  freq_true <- ytrue / exposure
  freq_pred <- yhat / exposure
  rmse <- sqrt(mean((freq_pred - freq_true)^2, na.rm = TRUE))
  mae  <- mean(abs(freq_pred - freq_true), na.rm = TRUE)
  c(nll = nll, rmse = rmse, mae = mae)
}

eval_sev <- function(data_test) {
  ytrue <- data_test$Severity
  yhat  <- data_test$prediction
  wcase <- data_test$ClaimNb
  nll  <- dev_gamma(ytrue, yhat, wcase)
  rmse <- sqrt(mean((yhat - ytrue)^2, na.rm = TRUE))
  mae  <- mean(abs(yhat - ytrue), na.rm = TRUE)
  c(nll = nll, rmse = rmse, mae = mae)
}

# ═══════════════════════════════════════════════
#  Phase 1/2: Frequency — 6-fold OOS
# ═══════════════════════════════════════════════
cat("\n══════════════════════════════════════════════\n")
cat("  Phase 1/2: Frequency GBM (fixed params)\n")
cat("══════════════════════════════════════════════\n")

t0 <- Sys.time()
pb <- progress_bar$new(
  format = "  Freq [:bar] fold :current/:total (:percent) elapsed :elapsed  eta :eta",
  total = 6, clear = FALSE, width = 72
)

freq_metrics_list <- list()

oos_freq_GBM <- lapply(1:6, function(fold) {
  data_trn <- df %>% filter(frac != fold)

  gbm_fit <- gbm::gbm(
    formula = as.formula(paste('ClaimNb ~ offset(log(Exposure)) +',
                               paste(feat_FR, collapse = ' + '))),
    data = data_trn,
    distribution = 'poisson',
    n.trees = FREQ_T,
    interaction.depth = FREQ_D,
    shrinkage = 0.01,
    bag.fraction = 0.75,
    n.minobsinnode = max(1, as.integer(0.01 * 0.75 * nrow(data_trn))),
    verbose = FALSE
  )

  pred_all <- predict_model.gbm(gbm_fit, df) * df$Exposure
  data_GBM <- bind_cols(df, prediction = pred_all)
  data_test <- data_GBM %>% filter(frac == fold)

  metrics <- eval_freq(data_test)
  freq_metrics_list[[fold]] <<- metrics
  cat(sprintf("  Freq fold %d  NLL=%.5f  RMSE=%.5f  MAE=%.5f\n",
              fold, metrics["nll"], metrics["rmse"], metrics["mae"]))
  pb$tick()
  list(data_GBM, metrics["nll"], gbm_fit)
})

cat(sprintf("  → Freq completed in %.1f min\n",
    as.numeric(difftime(Sys.time(), t0, units = "mins"))))

# ═══════════════════════════════════════════════
#  Phase 2/2: Severity — 6-fold OOS
# ═══════════════════════════════════════════════
cat("\n══════════════════════════════════════════════\n")
cat("  Phase 2/2: Severity GBM (fixed params)\n")
cat("══════════════════════════════════════════════\n")

t1 <- Sys.time()
sev_data <- df %>% filter(ClaimNb > 0)

pb <- progress_bar$new(
  format = "  Sev  [:bar] fold :current/:total (:percent) elapsed :elapsed  eta :eta",
  total = 6, clear = FALSE, width = 72
)

sev_metrics_list <- list()

oos_sev_GBM <- lapply(1:6, function(fold) {
  data_trn <- sev_data %>% filter(frac != fold)

  # CRAN gbm 不支持 distribution='gamma'，用 log(Severity) + Gaussian 替代
  data_trn_log <- data_trn %>% mutate(logSev = log(Severity))

  gbm_fit <- gbm::gbm(
    formula = as.formula(paste('logSev ~ ',
                               paste(feat_FR, collapse = ' + '))),
    data = data_trn_log,
    weights = ClaimNb,
    distribution = 'gaussian',
    n.trees = SEV_T,
    interaction.depth = SEV_D,
    shrinkage = 0.01,
    bag.fraction = 0.75,
    n.minobsinnode = max(1, as.integer(0.01 * 0.75 * nrow(data_trn))),
    verbose = FALSE
  )

  pred_log <- predict(gbm_fit, sev_data, n.trees = gbm_fit$n.trees, type = 'response')
  pred_all <- exp(pred_log)
  data_GBM <- bind_cols(sev_data, prediction = pred_all)
  data_test <- data_GBM %>% filter(frac == fold)

  metrics <- eval_sev(data_test)
  sev_metrics_list[[fold]] <<- metrics
  cat(sprintf("  Sev  fold %d  NLL=%.5f  RMSE=%.5f  MAE=%.5f\n",
              fold, metrics["nll"], metrics["rmse"], metrics["mae"]))
  pb$tick()
  list(data_GBM, metrics["nll"], gbm_fit)
})

cat(sprintf("  → Sev completed in %.1f min\n",
    as.numeric(difftime(Sys.time(), t1, units = "mins"))))

# ----- Save models -----
save(oos_freq_GBM, file = file.path(model_dir, 'oos_freq_GBM.RData'))
save(oos_sev_GBM,  file = file.path(model_dir, 'oos_sev_GBM.RData'))

# ----- PERFORMANCE SUMMARY -----
cat("\n══════════════════════════════════════════════\n")
cat("  Results Summary\n")
cat("══════════════════════════════════════════════\n")

# Build per-fold metrics data frames
freq_metrics_df <- tibble(
  fold = 1:6,
  nll  = sapply(freq_metrics_list, function(m) m["nll"]),
  rmse = sapply(freq_metrics_list, function(m) m["rmse"]),
  mae  = sapply(freq_metrics_list, function(m) m["mae"])
)

sev_metrics_df <- tibble(
  fold = 1:6,
  nll  = sapply(sev_metrics_list, function(m) m["nll"]),
  rmse = sapply(sev_metrics_list, function(m) m["rmse"]),
  mae  = sapply(sev_metrics_list, function(m) m["mae"])
)

# Save per-fold CSVs (same format as NAM: fold, nll, rmse, mae)
write_csv(freq_metrics_df, file.path(output_dir, "gbm_freq_cv_metrics.csv"))
write_csv(sev_metrics_df,  file.path(output_dir, "gbm_sev_cv_metrics.csv"))

cat("\nFreq per-fold metrics:\n")
print(freq_metrics_df)
cat(sprintf("\nFreq avg  NLL=%.5f  RMSE=%.5f  MAE=%.5f\n",
    mean(freq_metrics_df$nll), mean(freq_metrics_df$rmse), mean(freq_metrics_df$mae)))

cat("\nSev per-fold metrics:\n")
print(sev_metrics_df)
cat(sprintf("\nSev  avg  NLL=%.5f  RMSE=%.5f  MAE=%.5f\n",
    mean(sev_metrics_df$nll), mean(sev_metrics_df$rmse), mean(sev_metrics_df$mae)))

# Combined summary (for backward compatibility with deviance plot)
oos_results <- tibble(
  Fold = rep(1:6, 2),
  Problem = rep(c("Freq", "Sev"), each = 6),
  OOS = c(freq_metrics_df$nll, sev_metrics_df$nll)
)

oos_results %>%
  ggplot(aes(Fold, OOS, color = Problem)) +
  geom_line() + geom_point() +
  labs(title = "GBM Out-of-Sample NLL (Fixed Params)", y = "NLL (Deviance)") +
  theme_minimal()
ggsave(file.path(output_dir, "gbm_oos_deviance.png"), width = 7, height = 4)

# ----- Save OOF predictions -----
freq_oof <- bind_rows(lapply(1:6, function(fold) {
  oos_freq_GBM[[fold]][[1]] %>%
    filter(frac == fold) %>%
    select(IDpol, freq_pred_gbm = prediction)
})) %>% arrange(IDpol)

sev_oof <- bind_rows(lapply(1:6, function(fold) {
  oos_sev_GBM[[fold]][[1]] %>%
    filter(frac == fold) %>%
    select(IDpol, sev_pred_gbm = prediction)
})) %>% arrange(IDpol)

oof_preds <- freq_oof %>%
  left_join(sev_oof, by = "IDpol") %>%
  mutate(pp_pred_gbm = freq_pred_gbm * coalesce(sev_pred_gbm,
         mean(sev_oof$sev_pred_gbm, na.rm = TRUE)))

write_csv(oof_preds, file.path(output_dir, "gbm_oof_preds.csv"))

cat(sprintf("\nTotal time: %.1f min\n",
    as.numeric(difftime(Sys.time(), t0, units = "mins"))))
cat(paste("All done —", Sys.time(), "\n"))
