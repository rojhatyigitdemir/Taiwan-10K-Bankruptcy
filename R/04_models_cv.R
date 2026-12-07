# =====================================================================
# 04_models_cv.R - specify, tune and cross-validate all models
# Input : data/processed/split_objects.rds
# Output: output/models/cv_results.rds, output/tables/cv_summary.csv,
#         output/figures/fig05_tuning_*.png
# Uses the TRAINING set only. Every model is evaluated on the same folds.
# =====================================================================
source("R/00_setup.R")
s <- readRDS(paste0("data/processed/split_objects", SUFFIX, ".rds"))
folds <- s$folds
rec   <- s$recipes

# Tuning metric: ROC-AUC (stable with ~15 bankrupt firms per fold).
# PR-AUC and log-loss are recorded for the report.
cv_metrics <- metric_set(roc_auc, pr_auc, mn_log_loss)
ctrl_grid  <- control_grid(save_pred = TRUE, verbose = FALSE)
ctrl_res   <- control_resamples(save_pred = TRUE, verbose = FALSE)

# ---- 1. Model specifications ----
baseline_spec <- null_model() |> set_engine("parsnip") |> set_mode("classification")

logit_spec <- logistic_reg() |> set_engine("glm")

# Lasso: mixture = 1; path_values as in Lab 3 so glmnet reaches the grid values
lambda_grid <- tibble(penalty = 10^seq(-4, -0.5, length.out = if (QUICK) 10 else 30))
lasso_spec <- logistic_reg(penalty = tune(), mixture = 1) |>
  set_engine("glmnet", path_values = !!lambda_grid$penalty)  # !! stores the values, not the name

tree_spec <- decision_tree(cost_complexity = tune(), min_n = 10) |>
  set_engine("rpart") |> set_mode("classification")
tree_grid <- tibble(cost_complexity = 10^seq(-5, -1, length.out = if (QUICK) 5 else 13))

rf_spec <- rand_forest(mtry = tune(), min_n = tune(), trees = if (QUICK) 300 else 500) |>
  set_engine("ranger", importance = "permutation") |> set_mode("classification")
rf_grid <- if (QUICK) expand_grid(mtry = c(10, 30), min_n = 10) else
  expand_grid(mtry = c(3, 5, 10, 20), min_n = c(10, 25, 50))  # first run chose mtry = 5, min_n = 25 (grid edge)

# Balanced random forest (Chen, Liaw & Breiman 2004): every tree is grown on a
# bootstrap sample with as many solvent as bankrupt firms, so the trees see the
# rare class much more often. ranger's class-wise sample.fraction does this
# (order = factor levels: bankrupt, solvent). Probabilities are no longer
# calibrated, but the threshold is chosen on out-of-fold predictions anyway.
share_bankrupt <- mean(s$train$bankrupt == "bankrupt")
rf_bal_spec <- rand_forest(mtry = tune(), min_n = tune(), trees = if (QUICK) 500 else 1000) |>
  set_engine("ranger", importance = "permutation", replace = TRUE,
             sample.fraction = !!c(share_bankrupt, share_bankrupt)) |>
  set_mode("classification")
rf_bal_grid <- if (QUICK) expand_grid(mtry = 10, min_n = c(1, 5)) else
  expand_grid(mtry = c(3, 5, 10, 20), min_n = c(1, 5))

# Gradient boosting with XGBoost, set up as in Lab 3 (nthread = 1 for
# reproducible results; each tree uses a random 80% of the rows)
boost_spec <- boost_tree(trees = tune(), tree_depth = tune(), learn_rate = tune(),
                         min_n = 5, sample_size = 0.8) |>
  set_engine("xgboost", nthread = 1) |>
  set_mode("classification")
boost_grid <- if (QUICK) expand_grid(trees = 300, tree_depth = c(2, 4), learn_rate = 0.1) else
  expand_grid(trees = c(300, 600), tree_depth = c(2, 4, 6), learn_rate = c(0.03, 0.1))

# SVM: parsnip turns on kernlab's probability model, so we get probabilities
svm_spec <- svm_rbf(cost = tune(), rbf_sigma = tune()) |>
  set_engine("kernlab") |> set_mode("classification")
svm_grid <- if (QUICK) expand_grid(cost = c(1, 8), rbf_sigma = c(1e-3, 1e-2)) else
  expand_grid(cost = 2^c(1, 3, 5, 7), rbf_sigma = 10^c(-5, -4, -3, -2))  # first run chose cost = 32, sigma = 1e-4 (grid edge)

# ---- 2. Workflows: recipe + model ----
wfs <- list(
  baseline = workflow(rec$tree,   baseline_spec),
  logit    = workflow(rec$logit,  logit_spec),
  lasso    = workflow(rec$scaled, lasso_spec),
  tree     = workflow(rec$tree,   tree_spec),
  rf       = workflow(rec$tree,   rf_spec),
  rf_bal   = workflow(rec$tree,   rf_bal_spec),
  boost    = workflow(rec$tree,   boost_spec),
  svm      = workflow(rec$scaled, svm_spec)
)
grids <- list(lasso = lambda_grid, tree = tree_grid, rf = rf_grid, rf_bal = rf_bal_grid,
              boost = boost_grid, svm = svm_grid)

# ---- 3. Cross-validation / tuning ----
tune_results <- list()
for (m in names(wfs)) {
  t0 <- Sys.time()
  set.seed(SEED)
  tune_results[[m]] <- if (m %in% names(grids)) {
    tune_grid(wfs[[m]], resamples = folds, grid = grids[[m]],
              metrics = cv_metrics, control = ctrl_grid)
  } else {
    fit_resamples(wfs[[m]], resamples = folds, metrics = cv_metrics, control = ctrl_res)
  }
  cat(sprintf("%-8s done in %.1f min\n", m,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}

# ---- 4. Choose the hyperparameters ----
# Lasso and tree: one-standard-error rule (simplest model within 1 SE of the
# best), as in the lecture. Ensembles and SVM: best mean ROC-AUC.
best <- list(
  lasso  = select_by_one_std_err(tune_results$lasso, desc(penalty), metric = "roc_auc"),
  tree   = select_by_one_std_err(tune_results$tree, desc(cost_complexity), metric = "roc_auc"),
  rf     = select_best(tune_results$rf,     metric = "roc_auc"),
  rf_bal = select_best(tune_results$rf_bal, metric = "roc_auc"),
  boost  = select_best(tune_results$boost,  metric = "roc_auc"),
  svm    = select_best(tune_results$svm,    metric = "roc_auc")
)
# keep only the hyperparameter columns and .config
best <- imap(best, \(b, m) select(b, all_of(tune_args(wfs[[m]])$id), .config))

final_wfs <- imap(wfs, \(wf, m) if (m %in% names(best)) finalize_workflow(wf, best[[m]]) else wf)

# Out-of-fold predictions at the chosen hyperparameters (used for the threshold)
oof_preds <- imap(tune_results, \(res, m) {
  p <- if (m %in% names(best)) collect_predictions(res, parameters = best[[m]]) else collect_predictions(res)
  select(p, id, .row, truth = bankrupt, .pred_bankrupt)
})

# ---- 5. CV summary table ----
cv_summary <- imap_dfr(tune_results, \(res, m) {
  met <- collect_metrics(res)
  if (m %in% names(best)) met <- semi_join(met, best[[m]], by = ".config")
  params <- if (m %in% names(best)) {
    paste(names(select(best[[m]], -.config)), signif(unlist(select(best[[m]], -.config)), 3),
          sep = " = ", collapse = ", ")
  } else "-"
  met |> select(.metric, mean, std_err) |>
    mutate(model = m, hyperparameters = params)
}) |>
  pivot_wider(names_from = .metric, values_from = c(mean, std_err)) |>
  mutate(label = MODEL_LABELS[model], .before = 1) |>
  # constant score: PR-AUC = share of bankrupt firms (see utils.R)
  mutate(mean_pr_auc = if_else(model == "baseline", mean(s$train$bankrupt == "bankrupt"), mean_pr_auc),
         std_err_pr_auc = if_else(model == "baseline", 0, std_err_pr_auc)) |>
  arrange(desc(mean_roc_auc))
print(cv_summary |> select(label, mean_roc_auc, std_err_roc_auc, mean_pr_auc, hyperparameters))
save_table(cv_summary, paste0("table05_cv_summary", SUFFIX))

# ---- 6. Tuning plots ----
for (m in names(best)) {
  save_fig(autoplot(tune_results[[m]]) + labs(title = MODEL_LABELS[[m]]),
           paste0("fig05_tuning_", m, SUFFIX), width = 8, height = 4.5)
}

saveRDS(list(final_wfs = final_wfs, best = best, oof_preds = oof_preds,
             cv_summary = cv_summary, tune_results = tune_results),
        paste0("output/models/cv_results", SUFFIX, ".rds"))
