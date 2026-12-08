# =====================================================================
# 05_threshold_test.R - decision threshold, model comparison and choice of
#                       the final model on the TRAINING data (CV), then ONE
#                       evaluation of the final model on the test set
# Input : data/processed/split_objects.rds, output/models/cv_results.rds
# Output: output/tables/table06-table08, output/figures/fig06-fig07,
#         output/models/test_results.rds
# As in Lab 3: models are compared with cross-validation; the test set is
# only used to evaluate the chosen model, not to choose between models.
# =====================================================================
source("R/00_setup.R")
s  <- readRDS(paste0("data/processed/split_objects", SUFFIX, ".rds"))
cv <- readRDS(paste0("output/models/cv_results", SUFFIX, ".rds"))
oof <- cv$oof_preds

# ---- 1. Threshold from the out-of-fold predictions of the training set ----
# With COST_FN = 10 and COST_FP = 1 a firm is flagged once a miss becomes more
# expensive than a false alarm. For perfectly calibrated probabilities that
# point is 1 / (1 + 10) = 0.09 (Elkan, 2001); we estimate it from the
# out-of-fold predictions instead of assuming calibration.
thresholds <- imap_dfr(oof, \(p, m) {
  tibble(model = m,
         threshold = best_threshold(p$truth, p$.pred_bankrupt),
         threshold_ratio5  = best_threshold(p$truth, p$.pred_bankrupt, c_fn = 5),
         threshold_ratio20 = best_threshold(p$truth, p$.pred_bankrupt, c_fn = 20))
})
save_table(thresholds, paste0("table06_thresholds", SUFFIX))

# ---- 2. Model comparison: decision metrics per CV fold (mean and SE) ----
cv_decision <- imap_dfr(oof, \(p, m) {
  thr <- thresholds$threshold[thresholds$model == m]
  p |>
    group_by(id) |>
    group_modify(\(d, k) eval_metrics(d$truth, d$.pred_bankrupt, thr) |>
                   select(exp_cost, recall, precision, recall_at_10pct)) |>
    ungroup() |>
    summarise(across(c(exp_cost, recall, precision, recall_at_10pct),
                     list(mean = \(x) mean(x, na.rm = TRUE),
                          se   = \(x) sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x)))))) |>
    mutate(model = m, threshold = thr, .before = 1)
}) |>
  left_join(cv$cv_summary |> select(model, mean_roc_auc, std_err_roc_auc, mean_pr_auc,
                                    std_err_pr_auc, mean_brier_class), by = "model") |>
  mutate(label = MODEL_LABELS[model], .before = 1) |>
  arrange(exp_cost_mean)
print(cv_decision |> select(label, threshold, exp_cost_mean, exp_cost_se, recall_mean, mean_pr_auc))
save_table(cv_decision, paste0("table06b_cv_comparison", SUFFIX))

# ---- 3. Final model: lowest CV expected cost (rule set in 00_setup.R) ----
FINAL_MODEL <- cv_decision |> filter(model != "baseline") |> slice_min(exp_cost_mean, n = 1) |> pull(model)
cat("\nFinal model chosen by cross-validation:", MODEL_LABELS[[FINAL_MODEL]], "\n")
writeLines(MODEL_LABELS[[FINAL_MODEL]], paste0("output/tables/final_model", SUFFIX, ".txt"))

# Figure: CV comparison with +/- 1 standard error
p_cv <- cv_decision |>
  filter(model != "baseline") |>
  transmute(label, final = model == FINAL_MODEL,
            `Expected cost per firm (lower is better)` = exp_cost_mean,
            se_cost = exp_cost_se,
            `PR-AUC (higher is better)` = mean_pr_auc,
            se_pr = std_err_pr_auc) |>
  pivot_longer(c(`Expected cost per firm (lower is better)`, `PR-AUC (higher is better)`),
               names_to = "measure", values_to = "value") |>
  mutate(se = if_else(grepl("cost", measure), se_cost, se_pr),
         label = reorder(label, value)) |>
  ggplot(aes(value, label, color = final)) +
  geom_errorbarh(aes(xmin = value - se, xmax = value + se), height = 0.2) +
  geom_point(size = 2.5) +
  facet_wrap(~ measure, scales = "free_x") +
  scale_color_manual(values = c(`TRUE` = CLASS_COLORS[["bankrupt"]], `FALSE` = "grey40"), guide = "none") +
  labs(title = "Cross-validated comparison of the models (mean +/- 1 SE over 10 folds)",
       subtitle = "Red: final model (lowest expected cost)", x = NULL, y = NULL) +
  theme(plot.title.position = "plot")
save_fig(p_cv, paste0("fig06_cv_comparison", SUFFIX), width = 9, height = 4.5)

# Figure: expected cost by threshold (out-of-fold predictions)
cost_curves <- imap_dfr(oof, \(p, m) cost_curve(p$truth, p$.pred_bankrupt) |> mutate(model = m))
base_cost <- min(cost_curves$cost[cost_curves$model == "baseline"])
p_cost <- cost_curves |>
  filter(model %in% c("logit", "lasso", "rf", "boost")) |>
  mutate(label = MODEL_LABELS[model]) |>
  ggplot(aes(threshold, cost, color = label)) +
  geom_line() +
  geom_point(data = \(d) d |> group_by(label) |> slice_min(cost, n = 1, with_ties = FALSE), size = 2) +
  geom_hline(yintercept = base_cost, linetype = "dashed") +
  annotate("text", x = 0.45, y = base_cost, label = "baseline: flag no firm", vjust = -0.5, size = 3) +
  labs(title = "Expected cost per firm by classification threshold",
       subtitle = sprintf("Out-of-fold predictions on the training set; miss = %d, false alarm = %d",
                          COST_FN, COST_FP),
       x = "Threshold on P(bankrupt)", y = "Expected cost per firm", color = NULL) +
  coord_cartesian(xlim = c(0, 0.6)) +
  theme(legend.position = "bottom", plot.title.position = "plot")
save_fig(p_cost, paste0("fig06b_cost_curves", SUFFIX), width = 8, height = 5)

# ---- 4. Cost-ratio sensitivity (cross-validation, all models) ----
sens_cv <- imap_dfr(oof, \(p, m) {
  map_dfr(COST_RATIOS_SENSITIVITY, \(r) {
    thr <- best_threshold(p$truth, p$.pred_bankrupt, c_fn = r)
    eval_metrics(p$truth, p$.pred_bankrupt, thr, c_fn = r) |>
      transmute(model = m, cost_ratio = r, threshold = thr, recall, precision, fn, fp)
  })
}) |> filter(model != "baseline")
save_table(sens_cv, paste0("table08_cost_ratio_sensitivity_cv", SUFFIX))

# ---- 5. Fit on the full training set, predict the test set ----
# All tuned models are refitted on the full training set (needed for the
# interpretation in 06). Only the FINAL model's test result is used in the
# main text; the others are reported in an appendix for information only.
test_fits <- map(cv$final_wfs, \(wf) {
  set.seed(SEED)
  last_fit(wf, split = s$split, metrics = metric_set(roc_auc))
})
test_preds <- imap(test_fits, \(f, m) collect_predictions(f) |>
                     select(.row, truth = bankrupt, .pred_bankrupt))

test_metrics_all <- imap_dfr(test_preds, \(p, m) {
  thr <- thresholds$threshold[thresholds$model == m]
  eval_metrics(p$truth, p$.pred_bankrupt, thr) |> mutate(model = m, threshold = thr, .before = 1)
}) |>
  mutate(label = MODEL_LABELS[model], final = model == FINAL_MODEL, .before = 1)
save_table(test_metrics_all, paste0("table07b_test_all_models_appendix", SUFFIX))

final_test <- filter(test_metrics_all, final)
print(final_test |> select(label, threshold, fn, fp, recall, precision, specificity, roc_auc, pr_auc, brier, exp_cost))
save_table(final_test, paste0("table07_test_final_model", SUFFIX))

# Final model at the three cost ratios (thresholds from the training data)
sens_test <- map_dfr(COST_RATIOS_SENSITIVITY, \(r) {
  thr <- best_threshold(oof[[FINAL_MODEL]]$truth, oof[[FINAL_MODEL]]$.pred_bankrupt, c_fn = r)
  p <- test_preds[[FINAL_MODEL]]
  eval_metrics(p$truth, p$.pred_bankrupt, thr, c_fn = r) |>
    transmute(cost_ratio = r, threshold = thr, caught = sum(p$truth == "bankrupt") - fn,
              fp, recall, precision)
})
print(sens_test)
save_table(sens_test, paste0("table08b_cost_ratio_final_test", SUFFIX))

# ---- 6. ROC and precision-recall curves of the final model (test set) ----
fp_test <- test_preds[[FINAL_MODEL]]
prevalence <- mean(fp_test$truth == "bankrupt")
p_roc <- roc_curve(fp_test, truth, .pred_bankrupt) |>
  ggplot(aes(1 - specificity, sensitivity)) +
  geom_path(color = CLASS_COLORS[["bankrupt"]]) + geom_abline(linetype = "dashed") + coord_equal() +
  labs(title = paste("ROC curve:", MODEL_LABELS[[FINAL_MODEL]], "(test set)"),
       x = "False positive rate", y = "Recall")
p_pr <- pr_curve(fp_test, truth, .pred_bankrupt) |>
  ggplot(aes(recall, precision)) +
  geom_path(color = CLASS_COLORS[["bankrupt"]]) +
  geom_hline(yintercept = prevalence, linetype = "dashed") +
  labs(title = paste("Precision-recall curve:", MODEL_LABELS[[FINAL_MODEL]], "(test set)"),
       subtitle = "Dashed line: share of bankrupt firms (no-skill level)",
       x = "Recall", y = "Precision")
save_fig(p_roc, paste0("fig07a_roc_test", SUFFIX), width = 5.5, height = 5.5)
save_fig(p_pr, paste0("fig07b_pr_test", SUFFIX), width = 6, height = 5)

saveRDS(list(thresholds = thresholds, test_fits = test_fits, test_preds = test_preds,
             test_metrics_all = test_metrics_all, cv_decision = cv_decision,
             final_model = FINAL_MODEL, oof = oof),
        paste0("output/models/test_results", SUFFIX, ".rds"))
