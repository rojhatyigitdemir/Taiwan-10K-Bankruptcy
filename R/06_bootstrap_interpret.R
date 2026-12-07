# =====================================================================
# 06_bootstrap_interpret.R - uncertainty of the test results and
#                            interpretation of the fitted models
# Input : output/models/test_results.rds
# Output: output/tables/table09-table11, output/figures/fig08-fig11
# =====================================================================
source("R/00_setup.R")
tr <- readRDS(paste0("output/models/test_results", SUFFIX, ".rds"))

# ---- 1. Stratified bootstrap of the test set ----
# The test set has only ~64 bankrupt firms, so single numbers are noisy.
# We resample bankrupt and solvent test firms separately (keeping 64 / 1982),
# re-compute every metric for every model on the SAME resamples, and report
# percentile 95% intervals. Thresholds stay fixed (chosen on training data).
models <- setdiff(names(tr$test_preds), "baseline")
truth  <- tr$test_preds[[1]]$truth
stopifnot(all(map_lgl(tr$test_preds, \(p) identical(p$truth, truth))))
idx_pos <- which(truth == "bankrupt"); idx_neg <- which(truth == "solvent")

set.seed(SEED)
boot <- map_dfr(seq_len(N_BOOT), \(b) {
  i <- c(sample(idx_pos, replace = TRUE), sample(idx_neg, replace = TRUE))
  map_dfr(models, \(m) {
    thr <- tr$thresholds$threshold[tr$thresholds$model == m]
    eval_metrics(truth[i], tr$test_preds[[m]]$.pred_bankrupt[i], thr) |>
      select(recall, precision, f_meas, roc_auc, pr_auc, exp_cost, recall_at_10pct) |>
      mutate(model = m, b = b)
  })
})

boot_ci <- boot |>
  pivot_longer(-c(model, b), names_to = "metric") |>
  group_by(model, metric) |>
  summarise(lower = quantile(value, 0.025, na.rm = TRUE),
            upper = quantile(value, 0.975, na.rm = TRUE), .groups = "drop") |>
  left_join(tr$test_metrics |> select(model, recall, precision, f_meas, roc_auc, pr_auc, exp_cost, recall_at_10pct) |>
              pivot_longer(-model, names_to = "metric", values_to = "estimate"),
            by = c("model", "metric")) |>
  mutate(label = MODEL_LABELS[model], .before = 1)
save_table(boot_ci, paste0("table09_bootstrap_ci", SUFFIX))

# ---- 2. Paired differences against the final model ----
# Reference = the final model chosen in 05 by CV expected cost
# (chosen WITHOUT looking at the test set).
ref <- tr$final_model
diffs <- boot |>
  pivot_longer(-c(model, b), names_to = "metric") |>
  pivot_wider(names_from = model, values_from = value) |>
  pivot_longer(all_of(setdiff(models, ref)), names_to = "model", values_to = "value_model") |>
  mutate(diff = .data[[ref]] - value_model) |>
  group_by(model, metric) |>
  summarise(mean_diff = mean(diff, na.rm = TRUE),
            lower = quantile(diff, 0.025, na.rm = TRUE),
            upper = quantile(diff, 0.975, na.rm = TRUE), .groups = "drop") |>
  mutate(reference = ref, reliable = lower > 0 | upper < 0, .before = 1)
save_table(diffs, paste0("table10_bootstrap_differences", SUFFIX))
cat("Reference model:", ref, "\n")
print(filter(diffs, metric %in% c("roc_auc", "pr_auc", "exp_cost")), n = Inf)

p_ci <- boot_ci |>
  filter(metric %in% c("recall", "recall_at_10pct", "roc_auc", "pr_auc")) |>
  mutate(label = reorder(label, estimate, FUN = mean)) |>
  ggplot(aes(estimate, label)) +
  geom_errorbarh(aes(xmin = lower, xmax = upper), height = 0.2, color = "grey40") +
  geom_point(size = 2.2, color = CLASS_COLORS[["bankrupt"]]) +
  facet_wrap(~ metric, scales = "free_x",
             labeller = as_labeller(c(recall = "Recall at the cost-based threshold",
                                      recall_at_10pct = "Recall in the riskiest 10% of firms",
                                      roc_auc = "ROC-AUC", pr_auc = "PR-AUC"))) +
  labs(title = "Test-set performance with 95% bootstrap intervals",
       subtitle = sprintf("%d stratified bootstrap resamples of the test set", N_BOOT),
       x = NULL, y = NULL)
save_fig(p_ci + theme(plot.title.position = "plot"), paste0("fig08_bootstrap_ci", SUFFIX), width = 9, height = 6)

# ---- 3. Interpretation ----
dict <- readr::read_csv("output/tables/variable_dictionary.csv", show_col_types = FALSE)
label_of <- \(v) coalesce(dict$original[match(v, dict$variable)], v)

# 3a. Lasso: non-zero standardised coefficients
lasso_fit <- extract_fit_parsnip(tr$test_fits$lasso)
lasso_coefs <- tidy(lasso_fit) |>
  filter(term != "(Intercept)", estimate != 0) |>
  mutate(label = label_of(term),
         direction = if_else(estimate < 0, "raises P(bankrupt)", "lowers P(bankrupt)")) |>
  arrange(desc(abs(estimate)))
# Note: the event level is "bankrupt" (first level). glmnet models the SECOND
# level, so a NEGATIVE coefficient means a HIGHER bankruptcy probability.
save_table(lasso_coefs, paste0("table11_lasso_coefficients", SUFFIX))
cat("Lasso keeps", nrow(lasso_coefs), "predictors\n")

p_lasso <- lasso_coefs |>
  slice_head(n = 20) |>
  mutate(label = reorder(label, abs(estimate))) |>
  ggplot(aes(-estimate, label, fill = direction)) +
  geom_col() +
  scale_fill_manual(values = c(`raises P(bankrupt)` = CLASS_COLORS[["bankrupt"]],
                               `lowers P(bankrupt)` = "#2C3E50"), name = NULL) +
  labs(title = "Lasso: the 20 largest standardised effects",
       x = "Effect on the log-odds of bankruptcy (per 1 SD)", y = NULL) +
  theme(legend.position = "bottom", plot.title.position = "plot")
save_fig(p_lasso, paste0("fig09_lasso_coefficients", SUFFIX), width = 8, height = 6)

# 3b. Random forest: permutation importance
rf_fit <- extract_fit_parsnip(tr$test_fits$rf)
p_rf <- vip(rf_fit, num_features = 20, geom = "point") +
  labs(title = "Random forest: permutation importance (top 20)") +
  theme(plot.title.position = "plot")
save_fig(p_rf, paste0("fig10_rf_importance", SUFFIX), width = 8, height = 6)

# 3c. Gradient boosting: gain-based importance
boost_fit <- extract_fit_parsnip(tr$test_fits$boost)
p_boost <- vip(boost_fit, num_features = 20, geom = "point") +
  labs(title = "Gradient boosting: variable importance (gain, top 20)") +
  theme(plot.title.position = "plot")
save_fig(p_boost, paste0("fig10b_boost_importance", SUFFIX), width = 8, height = 6)

# 3d. Classification tree diagram
tree_fit <- extract_fit_engine(tr$test_fits$tree)
png(file.path("output/figures", paste0("fig11_tree", SUFFIX, ".png")),
    width = 10, height = 6, units = "in", res = 300)
rpart.plot(tree_fit, type = 2, extra = 104, roundint = FALSE,
           main = "Pruned classification tree")
dev.off()
