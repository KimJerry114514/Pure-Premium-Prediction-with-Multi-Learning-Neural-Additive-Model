# ----- SETUP R -----

# All setup is done in this section
# Installing and loading all packages
# Reading in data and small data prep
# Define metrics for later use

## ----- Install packages needed -----

# Make sure the installation of the GBM package is the one from Harry Southworth which includes Gamma deviance for GBM
#devtools::install_github("harrysouthworth/gbm")

used_packages <- c("sp", "vip","ggplot2",
                   "pdp","cplm","mltools",
                   "data.table", "tidyverse",
                   "gtools",
                   "gridExtra", "cowplot", "RColorBrewer",
                   "colorspace",
                   "xtable","progress",
                   "doParallel","pbapply", "gam")
suppressMessages(packages <- lapply(used_packages, FUN = function(x) {
  if (!require(x, character.only = TRUE)) {
    install.packages(x)
    library(x, character.only = TRUE)
  }
}))

## ----- Read in data -----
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
if (!dir.exists(model_dir)) dir.create(model_dir, recursive = TRUE)

# Reading the preprocessed CSV data
df <- read_csv(data_path, show_col_types = FALSE)

# Convert character columns to factors for GBM compatibility
char_cols <- sapply(df, is.character)
df[char_cols] <- lapply(df[char_cols], as.factor)

cat_FR <- c("Area","VehPower","VehBrand","Region", "VehGas", "VehAge", "DrivAge")
feat_FR <- c("VehPower", "VehAge", "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Area", "Density", "Region")

## ----- Prediction and loss functions -----

predict_model <- function(object, newdata) UseMethod('predict_model')

predict_model.gbm <- function(object, newdata) {
  suppressWarnings(predict(object, newdata, n.trees = object$n.trees, type = 'response'))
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

# -----
# ----- GBM -----

# For each data set, and each test fold, we tune a GBM
# With optimal tuning parameters we fit a GBM to calculate out-of-sample predictions and performance

# ----- Tuning Functions -----

# ──────────────────────────────────────────────────────────────
# 缩减后的调优网格（原始 25×10=250 组，现在 8×5=40 组）
#   原始：T = seq(100,5000,by=200) → 25 个值；  d = 1:10 → 10 个值
#   677K 行数据 × 250 组 × 5 val folds × 6 test folds = 7500 次 GBM → 根本跑不完
#   缩减后：40 × 5 × 6 = 1200 次 GBM，再加上并行，可在合理时间内完成
# ──────────────────────────────────────────────────────────────
tuning_grid <- expand.grid(T = seq(200, 3000, by = 400), d = c(1, 3, 5, 7, 9))
cat(sprintf("Tuning grid: %d combinations (T × d)\n", nrow(tuning_grid)))

# Function for tuning frequency models in cross-validation (parallel)
tune_GBM_freq <- function(data, data_feat, tune_grid, data_folds) {
  cat(paste("Tuning GBM Frequency —", Sys.time(), "\n"))

  pb <- progress_bar$new(
    format = "  Freq tuning [:bar] fold :current/:total (:percent) elapsed :elapsed  eta :eta",
    total = length(data_folds), clear = FALSE, width = 80
  )

  results <- lapply(data_folds, function(fold) {
    val_folds <- setdiff(data_folds, fold)
    val_tune_grid <- tidyr::expand_grid(tune_grid, Val_fold = val_folds)

    cl <- parallel::makeCluster(parallel::detectCores() - 1)
    clusterExport(cl, c('data', 'data_feat', 'tune_grid', 'data_folds',
                        'fold', 'val_folds', 'val_tune_grid'),
                  envir = environment())
    clusterExport(cl, c('predict_model', 'predict_model.gbm', 'dev_poiss'))
    clusterEvalQ(cl, { library(tidyverse); library(gbm) })

    val_errors <- parallel::parApply(cl, val_tune_grid, 1, function(param) {
      data_trn <- data %>% filter(frac != fold & frac != as.integer(param[3]))
      data_val <- data %>% filter(frac == as.integer(param[3]))

      gbm_fit <- gbm::gbm(
        formula = as.formula(paste('ClaimNb ~ offset(log(Exposure)) +',
                                   paste(data_feat, collapse = ' + '))),
        data = data_trn,
        distribution = 'poisson',
        n.trees = as.integer(param[1]),
        interaction.depth = as.integer(param[2]),
        shrinkage = 0.01,
        bag.fraction = 0.75,
        n.minobsinnode = max(1, as.integer(0.01 * 0.75 * nrow(data_trn))),
        verbose = FALSE
      )
      return(dev_poiss(data_val$ClaimNb,
                       predict_model.gbm(gbm_fit, data_val) * data_val$Exposure))
    })

    stopCluster(cl)

    col_name <- paste0("Var_Errors.", fold)
    result <- bind_cols(val_tune_grid, !!col_name := val_errors)
    pb$tick()
    result
  })

  output <- results %>%
    reduce(full_join, by = c("T", "d", "Val_fold")) %>%
    arrange(T, d, Val_fold)
  cat(paste("Freq tuning finished —", Sys.time(), "\n"))
  return(output)
}

# Function for tuning severity models in cross-validation (parallel)
tune_GBM_sev <- function(data, data_feat, tune_grid, data_folds) {
  cat(paste("Tuning GBM Severity —", Sys.time(), "\n"))

  pb <- progress_bar$new(
    format = "  Sev tuning  [:bar] fold :current/:total (:percent) elapsed :elapsed  eta :eta",
    total = length(data_folds), clear = FALSE, width = 80
  )

  results <- lapply(data_folds, function(fold) {
    val_folds <- setdiff(data_folds, fold)
    val_tune_grid <- tidyr::expand_grid(tune_grid, Val_fold = val_folds)

    cl <- parallel::makeCluster(parallel::detectCores() - 1)
    clusterExport(cl, c('data', 'data_feat', 'tune_grid', 'data_folds',
                        'fold', 'val_folds', 'val_tune_grid'),
                  envir = environment())
    clusterExport(cl, c('predict_model', 'predict_model.gbm', 'dev_gamma'))
    clusterEvalQ(cl, { library(tidyverse); library(gbm) })

    val_errors <- parallel::parApply(cl, val_tune_grid, 1, function(param) {
      data_trn <- data %>% filter(ClaimNb > 0) %>%
        filter(frac != fold & frac != as.integer(param[3])) %>%
        mutate(logSev = log(Severity))
      data_val <- data %>% filter(ClaimNb > 0) %>%
        filter(frac == as.integer(param[3]))

      gbm_fit <- gbm::gbm(
        formula = as.formula(paste('logSev ~ ',
                                   paste(data_feat, collapse = ' + '))),
        data = data_trn,
        weights = ClaimNb,
        distribution = 'gaussian',
        n.trees = as.integer(param[1]),
        interaction.depth = as.integer(param[2]),
        shrinkage = 0.01,
        bag.fraction = 0.75,
        n.minobsinnode = max(1, as.integer(0.01 * 0.75 * nrow(data_trn))),
        verbose = FALSE
      )
      pred_log <- predict(gbm_fit, data_val, n.trees = gbm_fit$n.trees, type = 'response')
      return(dev_gamma(data_val$Severity,
                       exp(pred_log),
                       data_val$ClaimNb))
    })

    stopCluster(cl)

    col_name <- paste0("Var_Errors.", fold)
    result <- bind_cols(val_tune_grid, !!col_name := val_errors)
    pb$tick()
    result
  })

  output <- results %>%
    reduce(full_join, by = c("T", "d", "Val_fold")) %>%
    arrange(T, d, Val_fold)
  cat(paste("Sev tuning finished —", Sys.time(), "\n"))
  return(output)
}

# ----- Tuning for all data sets -----
cat("\n══════════════════════════════════════════════\n")
cat("  Phase 1/4: Frequency Tuning\n")
cat("══════════════════════════════════════════════\n")
t_phase <- Sys.time()
tuning_freq_results <- tune_GBM_freq(df, feat_FR, tuning_grid, 1:6)
cat(sprintf("  → Phase 1 completed in %.1f min\n",
    as.numeric(difftime(Sys.time(), t_phase, units = "mins"))))
save(tuning_freq_results, file = file.path(model_dir, 'tuning_freq_results.RData'))

cat("\n══════════════════════════════════════════════\n")
cat("  Phase 2/4: Severity Tuning\n")
cat("══════════════════════════════════════════════\n")
t_phase <- Sys.time()
tuning_sev_results <- tune_GBM_sev(df, feat_FR, tuning_grid, 1:6)
cat(sprintf("  → Phase 2 completed in %.1f min\n",
    as.numeric(difftime(Sys.time(), t_phase, units = "mins"))))
save(tuning_sev_results, file = file.path(model_dir, 'tuning_sev_results.RData'))

# ----- OUT OF SAMPLE -----

# ----- Read in tuning results -----
load(file.path(model_dir, 'tuning_freq_results.RData'))
load(file.path(model_dir, 'tuning_sev_results.RData'))

# ----- Get optimal tuning parameters -----
get_opt_param <- function(tuning_results) {
  # 对每个 test fold，在其对应的 validation 误差列上取均值，然后选最小的 (T, d)
  err_cols <- grep("^Var_Errors\\.", colnames(tuning_results), value = TRUE)

  lapply(seq_along(err_cols), function(idx) {
    col <- err_cols[idx]
    tuning_results %>%
      filter(!is.na(.data[[col]])) %>%
      group_by(T, d) %>%
      summarise(mean_err = mean(.data[[col]], na.rm = TRUE), .groups = "drop") %>%
      slice_min(mean_err, n = 1) %>%
      mutate(Test_Fold = idx)
  })
}

opt_tuning_freq <- get_opt_param(tuning_freq_results)
opt_tuning_sev  <- get_opt_param(tuning_sev_results)

cat("Optimal freq tuning parameters per fold:\n")
print(bind_rows(opt_tuning_freq))
cat("Optimal sev tuning parameters per fold:\n")
print(bind_rows(opt_tuning_sev))

# ----- Fit a GBM and calculate OOS performance -----

fit_freq_GBM <- function(data, data_feat, parameters, data_folds) {
  cat(paste("Fitting GBM Frequency —", Sys.time(), "\n"))
  metrics_list <- list()
  pb <- progress_bar$new(
    format = "  Freq fitting [:bar] fold :current/:total (:percent) elapsed :elapsed  eta :eta",
    total = length(data_folds), clear = FALSE, width = 80
  )
  results <- lapply(data_folds, function(fold) {
    data_trn <- data %>% filter(frac != fold)
    param <- parameters[[fold]]

    gbm_fit <- gbm::gbm(
      formula = as.formula(paste('ClaimNb ~ offset(log(Exposure)) +',
                                 paste(data_feat, collapse = ' + '))),
      data = data_trn,
      distribution = 'poisson',
      n.trees = as.integer(param$T),
      interaction.depth = as.integer(param$d),
      shrinkage = 0.01,
      bag.fraction = 0.75,
      n.minobsinnode = max(1, as.integer(0.01 * 0.75 * nrow(data_trn))),
      verbose = FALSE
    )

    pred_all <- predict_model.gbm(gbm_fit, data) * data$Exposure
    data_GBM <- bind_cols(data, prediction = pred_all)
    data_test <- data_GBM %>% filter(frac == fold)

    metrics <- eval_freq(data_test)
    metrics_list[[fold]] <<- metrics
    cat(sprintf("  Freq fold %d  T=%d d=%d  NLL=%.5f  RMSE=%.5f  MAE=%.5f\n",
                fold, param$T, param$d, metrics["nll"], metrics["rmse"], metrics["mae"]))
    pb$tick()
    list(data_GBM, metrics["nll"], gbm_fit)
  })
  attr(results, "metrics") <- metrics_list
  results
}

fit_sev_GBM <- function(data, data_feat, parameters, data_folds) {
  cat(paste("Fitting GBM Severity —", Sys.time(), "\n"))
  sev_data <- data %>% filter(ClaimNb > 0)
  metrics_list <- list()
  pb <- progress_bar$new(
    format = "  Sev fitting  [:bar] fold :current/:total (:percent) elapsed :elapsed  eta :eta",
    total = length(data_folds), clear = FALSE, width = 80
  )
  results <- lapply(data_folds, function(fold) {
    data_trn <- sev_data %>% filter(frac != fold) %>%
      mutate(logSev = log(Severity))
    param <- parameters[[fold]]

    gbm_fit <- gbm::gbm(
      formula = as.formula(paste('logSev ~ ',
                                 paste(data_feat, collapse = ' + '))),
      data = data_trn,
      weights = ClaimNb,
      distribution = 'gaussian',
      n.trees = as.integer(param$T),
      interaction.depth = as.integer(param$d),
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
    metrics_list[[fold]] <<- metrics
    cat(sprintf("  Sev  fold %d  T=%d d=%d  NLL=%.5f  RMSE=%.5f  MAE=%.5f\n",
                fold, param$T, param$d, metrics["nll"], metrics["rmse"], metrics["mae"]))
    pb$tick()
    list(data_GBM, metrics["nll"], gbm_fit)
  })
  attr(results, "metrics") <- metrics_list
  results
}

cat("\n══════════════════════════════════════════════\n")
cat("  Phase 3/4: Frequency OOS Fitting\n")
cat("══════════════════════════════════════════════\n")
t_phase <- Sys.time()
oos_freq_GBM <- fit_freq_GBM(df, feat_FR, opt_tuning_freq, 1:6)
cat(sprintf("  → Phase 3 completed in %.1f min\n",
    as.numeric(difftime(Sys.time(), t_phase, units = "mins"))))

cat("\n══════════════════════════════════════════════\n")
cat("  Phase 4/4: Severity OOS Fitting\n")
cat("══════════════════════════════════════════════\n")
t_phase <- Sys.time()
oos_sev_GBM  <- fit_sev_GBM(df, feat_FR, opt_tuning_sev, 1:6)
cat(sprintf("  → Phase 4 completed in %.1f min\n",
    as.numeric(difftime(Sys.time(), t_phase, units = "mins"))))

# ----- Save results -----
save(oos_freq_GBM, file = file.path(model_dir, 'oos_freq_GBM.RData'))
save(oos_sev_GBM,  file = file.path(model_dir, 'oos_sev_GBM.RData'))

# ----- PERFORMANCE SUMMARY -----
cat("\n══════════════════════════════════════════════\n")
cat("  Results Summary\n")
cat("══════════════════════════════════════════════\n")

freq_ml <- attr(oos_freq_GBM, "metrics")
sev_ml  <- attr(oos_sev_GBM, "metrics")

freq_metrics_df <- tibble(
  fold = 1:6,
  nll  = sapply(freq_ml, function(m) m["nll"]),
  rmse = sapply(freq_ml, function(m) m["rmse"]),
  mae  = sapply(freq_ml, function(m) m["mae"])
)

sev_metrics_df <- tibble(
  fold = 1:6,
  nll  = sapply(sev_ml, function(m) m["nll"]),
  rmse = sapply(sev_ml, function(m) m["rmse"]),
  mae  = sapply(sev_ml, function(m) m["mae"])
)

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

oos_results <- tibble(
  Fold = rep(1:6, 2),
  Problem = rep(c("Freq", "Sev"), each = 6),
  OOS = c(freq_metrics_df$nll, sev_metrics_df$nll)
)

oos_results %>%
  ggplot(aes(Fold, OOS, color = Problem)) +
  geom_line() + geom_point() +
  labs(title = "GBM Out-of-Sample NLL", y = "NLL (Deviance)") +
  theme_minimal()
ggsave(file.path(output_dir, "gbm_oos_deviance.png"), width = 7, height = 4)

# ----- Save OOF predictions for comparison with other models -----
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
cat(paste("\nAll done —", Sys.time(), "\n"))

# ---- END ----
