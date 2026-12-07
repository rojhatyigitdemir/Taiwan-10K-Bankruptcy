# =====================================================================
# 07_imbalance_experiments.R - does resampling help to catch more
#                              bankruptcies? (training data only)
# Input : data/processed/split_objects.rds, output/models/cv_results.rds
# Output: output/tables/table12_imbalance_experiments.csv,
#         output/figures/fig12_imbalance_experiments.png
# Random forest and boosting are refitted on the SAME CV folds with their
# tuned hyperparameters, once with SMOTE and once with down-sampling.
# (The balanced random forest in 04 is the third resampling variant.)
# Lasso is left out: with SMOTE the synthetic points make the classes almost
# separable and glmnet stops converging, which is itself a warning sign.
# The themis steps only change the analysis part of each fold; assessment
# folds keep the real 3% bankruptcy share.
# =====================================================================
source("R/00_setup.R")
s  <- readRDS("data/processed/split_objects.rds")
cv <- readRDS("output/models/cv_results.rds")

MODELS  <- c("rf", "boost")
METHODS <- c("smote", "down")
cv_metrics <- metric_set(roc_auc, pr_auc)

experiment <- expand_grid(model = MODELS, method = METHODS) |>
  mutate(res = map2(model, method, \(m, meth) {
    wf  <- cv$final_wfs[[m]]
    rec <- add_imbalance_step(extract_preprocessor(wf), meth)
    set.seed(SEED)
    fit_resamples(wf |> update_recipe(rec), resamples = s$folds,
                  metrics = cv_metrics, control = control_resamples(save_pred = TRUE))
  }))

decision_metrics <- function(p) {
  thr <- best_threshold(p$truth, p$.pred_bankrupt)
  per_fold <- p |> group_by(id) |>
    group_modify(\(d, k) eval_metrics(d$truth, d$.pred_bankrupt, thr) |>
                   select(exp_cost, recall, recall_at_10pct, pr_auc, roc_auc)) |>
    ungroup()
  per_fold |>
    summarise(across(everything(), list(mean = mean, se = \(x) sd(x) / sqrt(length(x))), .names = "{.col}_{.fn}"),
              .groups = "drop") |>
    select(-starts_with("id_")) |>
    mutate(threshold = thr)
}

results <- bind_rows(
  map_dfr(MODELS, \(m) decision_metrics(cv$oof_preds[[m]]) |> mutate(model = m, method = "none")),
  decision_metrics(cv$oof_preds$rf_bal) |> mutate(model = "rf", method = "balanced bootstrap"),
  experiment |>
    mutate(metrics = map(res, \(r) decision_metrics(collect_predictions(r) |>
                                                      select(id, .row, truth = bankrupt, .pred_bankrupt)))) |>
    select(model, method, metrics) |> unnest(metrics)
) |>
  mutate(label = MODEL_LABELS[model], .before = 1) |>
  arrange(model, method)
print(results |> select(label, method, exp_cost_mean, exp_cost_se, recall_mean, recall_at_10pct_mean, pr_auc_mean, roc_auc_mean))
save_table(results, "table12_imbalance_experiments")

p <- results |>
  mutate(method = factor(method, levels = c("none", "balanced bootstrap", "down", "smote"))) |>
  ggplot(aes(method, exp_cost_mean, color = method)) +
  geom_pointrange(aes(ymin = exp_cost_mean - exp_cost_se, ymax = exp_cost_mean + exp_cost_se)) +
  facet_wrap(~ label, scales = "free_x") +
  labs(title = "Expected cost with and without resampling inside the folds",
       subtitle = "Cross-validated expected cost per firm (mean +/- 1 SE), miss = 10, false alarm = 1",
       x = NULL, y = "Expected cost per firm") +
  theme(legend.position = "none", plot.title.position = "plot")
save_fig(p, "fig12_imbalance_experiments", width = 8, height = 4)
