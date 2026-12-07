# =====================================================================
# run_all.R - reproduces the whole analysis from data/raw/data.csv
# Open Taiwan-10K-Bankruptcy.Rproj in RStudio, then: source("run_all.R")
# Fast smoke test from a terminal:  QUICK=1 Rscript run_all.R
# Robustness check with SMOTE:      IMBALANCE=smote Rscript run_all.R
# =====================================================================
scripts <- c("R/01_load_clean.R", "R/02_eda.R", "R/03_split_recipes.R",
             "R/04_models_cv.R", "R/05_threshold_test.R", "R/06_bootstrap_interpret.R",
             "R/07_imbalance_experiments.R")
for (f in scripts) {
  t0 <- Sys.time()
  message("\n==== ", f, " ====")
  source(f, local = new.env())
  message(sprintf("==== %s finished in %.1f min", f,
                  as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
writeLines(capture.output(sessionInfo()), "output/sessionInfo.txt")
