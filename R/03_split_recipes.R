# =====================================================================
# 03_split_recipes.R - train/test split, CV folds and preprocessing recipes
# Input : data/processed/bankruptcy_clean.rds
# Output: data/processed/split_objects.rds
# =====================================================================
source("R/00_setup.R")
df <- readRDS("data/processed/bankruptcy_clean.rds")

# ---- 1. Stratified 70/30 split: same bankruptcy share in both parts ----
# The test set is NOT touched again until 05_threshold_test.R.
set.seed(SEED)
split <- initial_split(df, prop = 0.7, strata = bankrupt)
train <- training(split)
test  <- testing(split)

# ---- 2. Stratified CV folds, created once and used for ALL models ----
set.seed(SEED)
folds <- vfold_cv(train, v = N_FOLDS, strata = bankrupt)

bind_rows(train = count(train, bankrupt), test = count(test, bankrupt), .id = "set") |>
  group_by(set) |> mutate(share = n / sum(n)) |> print()

# ---- 3. Recipes: every estimated step is learned on the training part only ----
# (a) Trees and random forest: only fill the NAs (training median).
rec_tree <- recipe(bankrupt ~ ., data = train) |>
  step_impute_median(all_numeric_predictors()) |>
  step_zv(all_predictors())

# (b) Lasso and SVM: fill NAs, drop near-zero-variance flags, make skewed
#     ratios more symmetric (Yeo-Johnson), standardise all predictors.
rec_scaled <- recipe(bankrupt ~ ., data = train) |>
  step_impute_median(all_numeric_predictors()) |>
  step_nzv(all_predictors()) |>
  step_YeoJohnson(all_numeric_predictors(), -ends_with("_extreme"),
                  -any_of("liability_assets_flag")) |>
  step_normalize(all_numeric_predictors())

# (c) Plain logistic regression: as (b), plus removing one of each pair of
#     ratios with |r| > 0.9 - without a penalty, near-duplicate ratios make
#     the coefficients unstable.
rec_logit <- rec_scaled |>
  step_corr(all_numeric_predictors(), threshold = 0.9)

# Robustness check only (IMBALANCE = "smote" / "down"); "none" changes nothing
rec_tree   <- add_imbalance_step(rec_tree)
rec_scaled <- add_imbalance_step(rec_scaled)
rec_logit  <- add_imbalance_step(rec_logit)

# ---- 4. How many predictors does each recipe keep? ----
n_pred <- map_int(list(tree = rec_tree, scaled = rec_scaled, logit = rec_logit),
                  \(r) ncol(bake(prep(r), new_data = NULL)) - 1)
print(n_pred)

saveRDS(list(split = split, train = train, test = test, folds = folds,
             recipes = list(tree = rec_tree, scaled = rec_scaled, logit = rec_logit)),
        paste0("data/processed/split_objects", SUFFIX, ".rds"))
