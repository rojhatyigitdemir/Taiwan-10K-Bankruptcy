# =====================================================================
# 09_paired_comparison.R - paired comparison of the models on the folds
#
# Why: all models use the same 10 folds, so their fold costs are paired.
# The difference per fold is a more precise comparison than two separate
# error bars. Fold-based standard errors are still somewhat too small,
# because the training sets of the folds overlap, so this is a guide,
# not a formal test.
#
# Input : output/models/cv_results.rds, output/tables/table06_thresholds.csv
# Output: output/tables/table14_paired_fold_comparison.csv
# =====================================================================
source("R/00_setup.R")
source("R/utils.R")

cv  <- readRDS("output/models/cv_results.rds")
thr <- readr::read_csv("output/tables/table06_thresholds.csv", show_col_types = FALSE)
models <- c("boost", "rf", "logit", "svm", "lasso", "tree")

# Expected cost per fold at each model's own threshold (cost ratio 10 : 1)
fold_cost <- purrr::map_dfr(models, \(m) {
  t <- thr$threshold[thr$model == m]
  cv$oof_preds[[m]] |>
    dplyr::mutate(y = truth == "bankrupt", flag = .pred_bankrupt >= t) |>
    dplyr::group_by(id) |>
    dplyr::summarise(cost = (10 * sum(y & !flag) + sum(!y & flag)) / dplyr::n(),
                     .groups = "drop") |>
    dplyr::mutate(model = m)
})
wide <- tidyr::pivot_wider(fold_cost, names_from = model, values_from = cost)

pairs <- tidyr::expand_grid(better = c("boost", "rf"), other = models) |>
  dplyr::filter(better != other, !(better == "rf" & other == "boost"))
tab <- purrr::pmap_dfr(pairs, \(better, other) {
  d <- wide[[other]] - wide[[better]]
  tibble::tibble(model = better, against = other,
                 mean_gap = mean(d), se_paired = sd(d) / sqrt(length(d)),
                 t_ratio = mean(d) / (sd(d) / sqrt(length(d))),
                 folds_won = sum(d > 0), folds = length(d))
})
save_table(tab, "table14_paired_fold_comparison")
print(tab, n = Inf)
