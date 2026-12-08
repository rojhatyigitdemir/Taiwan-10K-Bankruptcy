# =====================================================================
# 06_bootstrap_interpret.R - uncertainty and calibration of the final model
#                            on the test set, interpretation of the models
# Input : output/models/test_results.rds
# Output: output/tables/table09-table11, output/figures/fig08-fig11
# =====================================================================
source("R/00_setup.R")
tr <- readRDS(paste0("output/models/test_results", SUFFIX, ".rds"))
final <- tr$final_model
p_final <- tr$test_preds[[final]]
thr_final <- tr$thresholds$threshold[tr$thresholds$model == final]

# ---- 1. Stratified bootstrap of the test set (final model) ----
# The test set has only 64 bankrupt firms, so single numbers are noisy.
# Bankrupt and solvent test firms are resampled separately (keeping 64 / 1982)
# and every metric is recomputed; the threshold stays fixed (training data).
idx_pos <- which(p_final$truth == "bankrupt")
idx_neg <- which(p_final$truth == "solvent")
set.seed(SEED)
boot <- map_dfr(seq_len(N_BOOT), \(b) {
  i <- c(sample(idx_pos, replace = TRUE), sample(idx_neg, replace = TRUE))
  eval_metrics(p_final$truth[i], p_final$.pred_bankrupt[i], thr_final) |>
    select(recall, precision, specificity, roc_auc, pr_auc, brier, exp_cost, recall_at_10pct)
})
estimate <- eval_metrics(p_final$truth, p_final$.pred_bankrupt, thr_final)
boot_ci <- tibble(metric = names(boot),
                  estimate = unlist(estimate[names(boot)]),
                  lower = map_dbl(boot, \(x) quantile(x, 0.025, na.rm = TRUE)),
                  upper = map_dbl(boot, \(x) quantile(x, 0.975, na.rm = TRUE)))
print(boot_ci)
save_table(boot_ci, paste0("table09_final_model_bootstrap_ci", SUFFIX))

# ---- 2. Calibration of the final model (test set) ----
# Are the predicted probabilities right on average? Firms are grouped into
# ten groups by predicted probability; in each group the mean prediction is
# compared with the observed share of bankrupt firms (95% Wilson interval).
# Brier score = mean squared difference between probability and outcome;
# a model that always predicts the base rate p scores p * (1 - p).
prev <- mean(p_final$truth == "bankrupt")
calib <- p_final |>
  mutate(y = as.integer(truth == "bankrupt"),
         group = ntile(.pred_bankrupt, 10)) |>
  group_by(group) |>
  summarise(n = n(), predicted = mean(.pred_bankrupt), observed = mean(y), events = sum(y)) |>
  mutate(ci = map2(events, n, \(k, n) prop.test(k, n, correct = FALSE)$conf.int),
         lower = map_dbl(ci, 1), upper = map_dbl(ci, 2)) |>
  select(-ci)
save_table(calib, paste0("table10_calibration_final", SUFFIX))
cat(sprintf("Brier score: %.4f (base-rate model: %.4f)\n", estimate$brier, prev * (1 - prev)))

lim <- max(c(calib$upper, calib$predicted)) * 1.05
p_cal <- ggplot(calib, aes(predicted, observed)) +
  geom_abline(linetype = "dashed", color = "grey50") +
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0, color = "grey40") +
  geom_point(size = 2.5, color = CLASS_COLORS[["bankrupt"]]) +
  coord_equal(xlim = c(0, lim), ylim = c(0, lim)) +
  labs(title = paste("Calibration of the final model:", MODEL_LABELS[[final]]),
       subtitle = sprintf("Test set, ten groups of about 205 firms; Brier score %.3f (base-rate model %.3f)",
                          estimate$brier, prev * (1 - prev)),
       x = "Mean predicted probability of bankruptcy", y = "Observed share of bankrupt firms") +
  theme(plot.title.position = "plot")
save_fig(p_cal, paste0("fig08_calibration_final", SUFFIX), width = 6.5, height = 6.5)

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
  labs(title = "Lasso: selected ratios and their standardised effects",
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
