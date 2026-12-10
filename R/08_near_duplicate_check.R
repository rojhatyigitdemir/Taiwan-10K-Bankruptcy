# =====================================================================
# 08_near_duplicate_check.R - robustness: is the test score driven by
# "twins" of test firms in the training set?
#
# Why: the data have no firm ID and no year. One row is most likely one
# firm in one year, so the same firm may sit in training and in test.
# Check: for every test row, find its nearest training row. Then drop the
# test rows with the closest twins and score the models again on the rest.
# If the scores hold, the result does not depend on near-copies.
#
# Input : data/processed/split_objects.rds, output/models/test_results.rds
# Output: output/tables/table13_near_duplicates.csv (+ _knn, _dist)
#         output/figures/fig13_near_duplicates.png
# =====================================================================
source("R/00_setup.R")
source("R/utils.R")
library(FNN)

s   <- readRDS("data/processed/split_objects.rds")
res <- readRDS("output/models/test_results.rds")
train <- s$train
test  <- s$test

# ---- 1. A common space for distances --------------------------------
# Only the continuous ratios (no flags, no log sizes, no target).
num_cols <- names(train)[vapply(train, is.numeric, logical(1))]
num_cols <- num_cols[!grepl("_extreme", num_cols)]
num_cols <- num_cols[vapply(train[num_cols], function(v) dplyr::n_distinct(v) > 2, logical(1))]

# Missing (former huge) values -> training median; then each ratio is
# turned into its percentile rank in the TRAINING data, so every ratio
# has the same scale and outliers do not dominate.
to_rank <- function(x_train, x_new) {
  med <- median(x_train, na.rm = TRUE)
  x_train[is.na(x_train)] <- med
  x_new[is.na(x_new)] <- med
  f <- ecdf(x_train)
  list(tr = f(x_train), te = f(x_new))
}
ranked <- lapply(num_cols, function(c) to_rank(train[[c]], test[[c]]))
R_tr <- sapply(ranked, `[[`, "tr")
R_te <- sapply(ranked, `[[`, "te")
p <- ncol(R_tr)

# ---- 2. Nearest training neighbour of every test row ----------------
# Distance = root mean squared difference in percentile ranks (0 = identical).
nn_te <- get.knnx(R_tr, R_te, k = 1)
d_test <- as.vector(nn_te$nn.dist) / sqrt(p)
# Reference: nearest OTHER training row of every training row.
nn_tr <- get.knn(R_tr, k = 1)
d_train <- as.vector(nn_tr$nn.dist) / sqrt(p)

dist_tab <- tibble(
  set = c("test -> train", "train -> train"),
  min = c(min(d_test), min(d_train)),
  p05 = c(quantile(d_test, .05), quantile(d_train, .05)),
  p25 = c(quantile(d_test, .25), quantile(d_train, .25)),
  median = c(median(d_test), median(d_train)),
  exact_copies = c(sum(d_test == 0), sum(d_train == 0))
)
print(dist_tab)
save_table(dist_tab, "table13b_nn_distances")

# Does a bankrupt test row have a bankrupt nearest neighbour?
nn_label <- train$bankrupt[nn_te$nn.index[, 1]]
cat("Bankrupt test rows whose nearest training row is also bankrupt:",
    sum(test$bankrupt == "bankrupt" & nn_label == "bankrupt"), "of",
    sum(test$bankrupt == "bankrupt"), "\n")

# ---- 3. A pure "look-up" model: 5-nearest-neighbour vote ------------
# If same-firm twins drove the results, copying the label of the closest
# training rows would already work very well.
nn5 <- get.knnx(R_tr, R_te, k = 5)
knn_score <- rowMeans(matrix(train$bankrupt[nn5$nn.index] == "bankrupt", ncol = 5))
knn_tab <- tibble(truth = test$bankrupt, .pred_bankrupt = knn_score) |>
  summarise(roc_auc = roc_auc_vec(truth, .pred_bankrupt, event_level = "first"),
            pr_auc  = pr_auc_vec(truth, .pred_bankrupt, event_level = "first"))
print(knn_tab)
save_table(knn_tab, "table13c_knn_lookup")

# ---- 4. Score the models again without the closest twins -------------
thr <- res$thresholds
keep_rules <- c(all = 0, drop_closest_10 = .10, drop_closest_25 = .25, drop_closest_50 = .50)
models <- c("logit", "lasso", "tree", "rf", "boost", "svm")

rows <- list()
for (rule in names(keep_rules)) {
  cut  <- if (keep_rules[[rule]] == 0) -Inf else quantile(d_test, keep_rules[[rule]])
  keep <- d_test > cut
  for (m in models) {
    pr <- res$test_preds[[m]]
    t  <- thr$threshold[thr$model == m]
    sub <- tibble(truth = test$bankrupt, .pred_bankrupt = pr$.pred_bankrupt)[keep, ]
    flag <- sub$.pred_bankrupt >= t
    tp <- sum(flag & sub$truth == "bankrupt"); fn <- sum(!flag & sub$truth == "bankrupt")
    fp <- sum(flag & sub$truth != "bankrupt")
    rows[[length(rows) + 1]] <- tibble(
      subset = rule, model = m, n = nrow(sub), bankrupt = tp + fn,
      recall = tp / (tp + fn), precision = ifelse(tp + fp > 0, tp / (tp + fp), NA_real_),
      exp_cost = (COST_FN * fn + COST_FP * fp) / nrow(sub),
      roc_auc = roc_auc_vec(sub$truth, sub$.pred_bankrupt, event_level = "first"),
      pr_auc  = pr_auc_vec(sub$truth, sub$.pred_bankrupt, event_level = "first"))
  }
}
tab <- bind_rows(rows) |> mutate(across(where(is.double), ~ round(.x, 3)))
print(tab, n = Inf)
save_table(tab, "table13_near_duplicates")

# ---- 5. Figure: PR-AUC of each model as the closest twins are removed --
fig <- tab |>
  mutate(subset = factor(subset, levels = names(keep_rules),
                         labels = c("All test rows", "Closest 10%\nremoved",
                                    "Closest 25%\nremoved", "Closest 50%\nremoved")),
         model = MODEL_LABELS[model]) |>
  ggplot(aes(subset, pr_auc, group = model, colour = model == MODEL_LABELS[["boost"]])) +
  geom_line(linewidth = 0.8) + geom_point(size = 2.5) +
  scale_colour_manual(values = c(`TRUE` = "#D9480F", `FALSE` = "grey60"), guide = "none") +
  geom_text(data = \(d) dplyr::filter(d, subset == "Closest 50%\nremoved"),
            aes(label = model), hjust = -0.1, size = 3.2, colour = "grey20") +
  scale_x_discrete(expand = expansion(add = c(0.3, 1.4))) +
  labs(x = NULL, y = "PR-AUC on the test set",
       title = "Scores without the closest training 'twins'") +
  theme_minimal(base_size = 12)
save_fig(fig, "fig13_near_duplicates", width = 8, height = 4.5)
