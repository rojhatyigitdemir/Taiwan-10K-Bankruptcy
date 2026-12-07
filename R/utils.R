# =====================================================================
# utils.R - small helper functions used by several scripts
# =====================================================================

# Column names: "  ROA(A) before interest and % after tax" -> "roa_a_before_interest_and_after_tax"
clean_names_simple <- function(x) {
  x <- tolower(trimws(x))
  x <- gsub("[^a-z0-9]+", "_", x)
  gsub("^_+|_+$", "", x)
}

# Turn bankruptcy probabilities into classes at a given threshold.
# "bankrupt" is the FIRST level, so yardstick treats it as the event.
classify <- function(prob, threshold) {
  factor(if_else(prob >= threshold, "bankrupt", "solvent"),
         levels = c("bankrupt", "solvent"))
}

# Expected misclassification cost per firm for a grid of thresholds
cost_curve <- function(truth, prob, c_fn = COST_FN, c_fp = COST_FP,
                       thresholds = seq(0.01, 0.99, by = 0.01)) {
  pos <- truth == "bankrupt"
  tibble(threshold = thresholds) |>
    mutate(
      fn   = map_int(threshold, \(t) sum(pos & prob < t)),
      fp   = map_int(threshold, \(t) sum(!pos & prob >= t)),
      cost = (c_fn * fn + c_fp * fp) / length(truth)
    )
}

# Threshold with the lowest expected cost (ties: the lowest threshold)
best_threshold <- function(truth, prob, c_fn = COST_FN, c_fp = COST_FP) {
  cc <- cost_curve(truth, prob, c_fn, c_fp)
  cc$threshold[which.min(cc$cost)]
}

# Share of bankruptcies caught if the analyst reviews the riskiest `rate` share
# of all firms (e.g. the top 10%). Easy to explain: "with a review budget of
# 10% of the portfolio, we catch X% of the firms that later fail".
# Ties (e.g. a tree gives the same probability to many firms) are split
# evenly: firms tied at the cut-off count with the share that fits the budget,
# which equals the expected result of breaking ties at random.
recall_at_alert_rate <- function(truth, prob, rate = ALERT_RATE) {
  k <- ceiling(rate * length(prob))
  cutoff <- sort(prob, decreasing = TRUE)[k]
  above <- prob > cutoff
  tied  <- prob == cutoff
  share_of_tied <- (k - sum(above)) / sum(tied)
  pos <- truth == "bankrupt"
  (sum(pos & above) + share_of_tied * sum(pos & tied)) / sum(pos)
}

# All evaluation metrics at one threshold, returned as a one-row tibble
eval_metrics <- function(truth, prob, threshold, c_fn = COST_FN, c_fp = COST_FP) {
  d <- tibble(truth = truth, .pred_bankrupt = prob,
              .pred_class = classify(prob, threshold))
  ms <- metric_set(recall, precision, f_meas, specificity, bal_accuracy,
                   roc_auc, pr_auc)
  out <- suppressWarnings(ms(d, truth = truth, estimate = .pred_class, .pred_bankrupt))
  # A constant score (majority-class baseline) has a PR curve of one point;
  # its PR-AUC is the share of bankrupt firms. yardstick would report ~0.5.
  if (n_distinct(prob) == 1) out$.estimate[out$.metric == "pr_auc"] <- mean(truth == "bankrupt")
  fn <- sum(d$truth == "bankrupt" & d$.pred_class == "solvent")
  fp <- sum(d$truth == "solvent"  & d$.pred_class == "bankrupt")
  out |>
    select(metric = .metric, estimate = .estimate) |>
    bind_rows(tibble(metric = c("exp_cost", "fn", "fp", "recall_at_10pct"),
                     estimate = c((c_fn * fn + c_fp * fp) / nrow(d), fn, fp,
                                  recall_at_alert_rate(truth, prob)))) |>
    pivot_wider(names_from = metric, values_from = estimate)
}

# Add an imbalance step (only used for the robustness check).
# themis steps have skip = TRUE: they act on the analysis part of each fold
# and on the training set, never on assessment folds or the test set.
add_imbalance_step <- function(rec, method = IMBALANCE) {
  switch(method,
         none  = rec,
         smote = rec |> themis::step_smote(bankrupt, over_ratio = 0.25, seed = SEED),
         down  = rec |> themis::step_downsample(bankrupt, under_ratio = 4, seed = SEED),
         stop("IMBALANCE must be 'none', 'smote' or 'down'"))
}

MODEL_LABELS <- c(
  baseline = "Majority-class baseline",
  logit    = "Logistic regression",
  lasso    = "Lasso logistic regression",
  tree     = "Classification tree",
  rf       = "Random forest",
  rf_bal   = "Balanced random forest",
  boost    = "Gradient boosting (XGBoost)",
  svm      = "SVM (radial kernel)",
  ensemble = "Ensemble (RF + boosting + Lasso)"
)

# Wrap long labels for plot facets (base R, no stringr needed)
wrap_label <- function(x, width = 30) {
  vapply(x, \(s) paste(strwrap(s, width), collapse = "\n"), character(1), USE.NAMES = FALSE)
}
