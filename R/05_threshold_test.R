# =====================================================================
# 05_threshold_test.R - decision threshold and final-model choice on the
#                       TRAINING data, then ONE evaluation on the test set
# Input : data/processed/split_objects.rds, output/models/cv_results.rds
# Output: output/tables/table06-table08, output/figures/fig06-fig07,
#         output/models/test_results.rds
# =====================================================================
source("R/00_setup.R")
s  <- readRDS(paste0("data/processed/split_objects", SUFFIX, ".rds"))
cv <- readRDS(paste0("output/models/cv_results", SUFFIX, ".rds"))

# ---- 1. Ensemble: average probability of RF, boosting and Lasso ----
# Fixed in advance (three different model families, no extra tuning).
ENSEMBLE_MEMBERS <- c("rf", "boost", "lasso")
avg_preds <- function(pred_list) {
  reduce(pred_list[ENSEMBLE_MEMBERS], \(a, b) {
    inner_join(a, select(b, .row, p2 = .pred_bankrupt), by = ".row") |>
      mutate(.pred_bankrupt = .pred_bankrupt + p2) |> select(-p2)
  }) |>
    mutate(.pred_bankrupt = .pred_bankrupt / length(ENSEMBLE_MEMBERS))
}
oof <- cv$oof_preds
oof$ensemble <- avg_preds(oof)

# ---- 2. Threshold from the out-of-fold predictions of the training set ----
# With COST_FN = 10 and COST_FP = 1 a firm is flagged once a miss becomes more
# expensive than a false alarm. For perfectly calibrated probabilities that
# point is 1 / (1 + 10) = 0.09; we estimate it from the out-of-fold
# predictions instead of assuming calibration.
thresholds <- imap_dfr(oof, \(p, m) {
  tibble(model = m,
         threshold = best_threshold(p$truth, p$.pred_bankrupt),
         threshold_ratio5  = best_threshold(p$truth, p$.pred_bankrupt, c_fn = 5),
         threshold_ratio20 = best_threshold(p$truth, p$.pred_bankrupt, c_fn = 20))
})
save_table(thresholds, paste0("table06_thresholds", SUFFIX))

# ---- 3. Decision metrics per CV fold -> mean and standard error ----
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
  mutate(label = MODEL_LABELS[model], .before = 1) |>
  arrange(exp_cost_mean)
print(cv_decision |> select(label, threshold, exp_cost_mean, exp_cost_se, recall_mean, recall_at_10pct_mean))
save_table(cv_decision, paste0("table06b_cv_decision_metrics", SUFFIX))

# ---- 4. Final model: lowest CV expected cost (rule set in 00_setup.R) ----
FINAL_MODEL <- cv_decision |> filter(model != "baseline") |> slice_min(exp_cost_mean, n = 1) |> pull(model)
cat("\nFinal model chosen by cross-validation:", MODEL_LABELS[[FINAL_MODEL]], "\n")
writeLines(FINAL_MODEL, paste0("output/tables/final_model", SUFFIX, ".txt"))

cost_curves <- imap_dfr(oof, \(p, m) cost_curve(p$truth, p$.pred_bankrupt) |> mutate(model = m))
show_models <- unique(c(FINAL_MODEL, "rf", "boost", "lasso", "ensemble"))
base_cost <- min(cost_curves$cost[cost_curves$model == "baseline"])
p_cost <- cost_curves |>
  filter(model %in% show_models) |>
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
  theme(legend.position = "bottom", plot.title.position = "plot") +
  guides(color = guide_legend(nrow = 2))
save_fig(p_cost, paste0("fig06_cost_curves", SUFFIX), width = 8, height = 5)

# ---- 5. Fit on the full training set, predict the test set (once) ----
test_fits <- map(cv$final_wfs, \(wf) {
  set.seed(SEED)
  last_fit(wf, split = s$split, metrics = metric_set(roc_auc))
})
test_preds <- imap(test_fits, \(f, m) collect_predictions(f) |>
                     select(.row, truth = bankrupt, .pred_bankrupt))
test_preds$ensemble <- avg_preds(test_preds)

# ---- 6. Test-set metrics at the cost-based threshold ----
test_metrics <- imap_dfr(test_preds, \(p, m) {
  thr <- thresholds$threshold[thresholds$model == m]
  eval_metrics(p$truth, p$.pred_bankrupt, thr) |> mutate(model = m, threshold = thr, .before = 1)
}) |>
  mutate(label = MODEL_LABELS[model], final = model == FINAL_MODEL, .before = 1) |>
  arrange(exp_cost)
print(test_metrics |> select(label, final, recall, precision, fn, fp, roc_auc, pr_auc, recall_at_10pct, exp_cost))
save_table(test_metrics, paste0("table07_test_metrics", SUFFIX))

# ---- 7. Sensitivity to the cost ratio (5, 10, 20) ----
sens <- imap_dfr(test_preds, \(p, m) {
  map_dfr(COST_RATIOS_SENSITIVITY, \(r) {
    thr <- best_threshold(oof[[m]]$truth, oof[[m]]$.pred_bankrupt, c_fn = r)
    eval_metrics(p$truth, p$.pred_bankrupt, thr, c_fn = r) |>
      transmute(model = m, cost_ratio = r, threshold = thr, recall, precision, fn, fp, exp_cost)
  })
}) |> filter(model != "baseline")
save_table(sens, paste0("table08_cost_ratio_sensitivity", SUFFIX))

# ---- 8. ROC and precision-recall curves on the test set ----
curves_in <- imap_dfr(test_preds[show_models], \(p, m) mutate(p, model = MODEL_LABELS[[m]])) |>
  group_by(model)
roc_df <- roc_curve(curves_in, truth, .pred_bankrupt)
pr_df  <- pr_curve(curves_in, truth, .pred_bankrupt)
prevalence <- mean(s$test$bankrupt == "bankrupt")

p_roc <- ggplot(roc_df, aes(1 - specificity, sensitivity, color = model)) +
  geom_path() + geom_abline(linetype = "dashed") + coord_equal() +
  labs(title = "ROC curves (test set)", x = "False positive rate", y = "Recall", color = NULL) +
  guides(color = guide_legend(ncol = 2))
p_pr <- ggplot(pr_df, aes(recall, precision, color = model)) +
  geom_path() + geom_hline(yintercept = prevalence, linetype = "dashed") +
  labs(title = "Precision-recall curves (test set)",
       subtitle = "Dashed line: share of bankrupt firms (no-skill level)",
       x = "Recall", y = "Precision", color = NULL) +
  guides(color = guide_legend(ncol = 2))
save_fig(p_roc + theme(legend.position = "bottom"), paste0("fig07a_roc_test", SUFFIX), width = 6, height = 6.5)
save_fig(p_pr + theme(legend.position = "bottom"), paste0("fig07b_pr_test", SUFFIX), width = 6, height = 5.5)

saveRDS(list(thresholds = thresholds, test_fits = test_fits, test_preds = test_preds,
             test_metrics = test_metrics, cv_decision = cv_decision, final_model = FINAL_MODEL,
             oof = oof),
        paste0("output/models/test_results", SUFFIX, ".rds"))
