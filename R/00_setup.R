# =====================================================================
# 00_setup.R - packages, paths and global settings
# Sourced at the top of every other script.
# =====================================================================

# ---- packages ----
# tidymodels : recipes, parsnip, rsample, tune, workflows, yardstick (as in Lab 3)
# glmnet     : Lasso logistic regression
# rpart      : classification tree      | rpart.plot : drawing the tree
# ranger     : random forest (also the class-balanced version)
# xgboost    : gradient boosting
# kernlab    : support vector machine with radial kernel
# themis     : SMOTE / down-sampling inside the training folds (robustness check)
# vip        : variable importance plots
pkgs <- c("tidymodels", "glmnet", "rpart", "rpart.plot", "ranger",
          "xgboost", "kernlab", "themis", "vip")
missing_pkgs <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(missing_pkgs) > 0) install.packages(missing_pkgs)

suppressPackageStartupMessages({
  library(tidymodels)
  library(rpart.plot)
  library(vip)
})
tidymodels_prefer()

# ---- global settings ----
SEED    <- 2026
COST_FN <- 10   # cost of a missed bankruptcy (false negative)
COST_FP <- 1    # cost of a false alarm (false positive)
COST_RATIOS_SENSITIVITY <- c(5, 10, 20)
ALERT_RATE <- 0.10  # review budget: share of firms an analyst can check

# Final model rule, fixed BEFORE looking at any test result:
# the model with the lowest cross-validated expected cost at its own
# cost-based threshold. If another model is within one standard error and
# is simpler, the report discusses it, but the rule decides.

# QUICK=1 runs a fast smoke test (fewer folds, smaller grids, fewer bootstraps).
# Use it to check that everything runs; report results only from a full run.
QUICK   <- identical(Sys.getenv("QUICK"), "1")
N_FOLDS <- if (QUICK) 5 else 10
N_BOOT  <- if (QUICK) 200 else 2000

# Imbalance handling: "none" (main analysis, threshold moving only),
# "smote" or "down" (robustness check, applied inside the training folds only)
IMBALANCE <- Sys.getenv("IMBALANCE", "none")
SUFFIX    <- if (IMBALANCE == "none") "" else paste0("_", IMBALANCE)

# ---- parallel processing for tuning ----
N_CORES <- as.integer(Sys.getenv("CORES", max(1, parallel::detectCores() - 1)))
if (packageVersion("tune") >= "1.2.0") {
  future::plan(future::multisession, workers = N_CORES)
} else {
  doParallel::registerDoParallel(cores = N_CORES)
}

# ---- folders and plot style ----
for (d in c("data/processed", "output/figures", "output/tables", "output/models")) {
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
}
theme_set(theme_minimal(base_size = 11))
CLASS_COLORS <- c(bankrupt = "#C0392B", solvent = "#7F8C8D")

save_fig <- function(plot, name, width = 7, height = 4.5) {
  ggsave(file.path("output/figures", paste0(name, ".png")), plot,
         width = width, height = height, dpi = 300, bg = "white")
}
save_table <- function(x, name) {
  readr::write_csv(x, file.path("output/tables", paste0(name, ".csv")))
}

source("R/utils.R")
