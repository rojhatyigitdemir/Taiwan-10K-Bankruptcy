# =====================================================================
# run_all.R - reproduces the whole analysis from data/raw/data.csv
# Open Taiwan-10K-Bankruptcy.Rproj in RStudio, then: source("run_all.R")
# Fast check from a terminal:        QUICK=1 Rscript run_all.R
# Each script runs in its own R process. This keeps the scripts independent
# and avoids a known freeze when parallel workers are started after xgboost
# has been loaded in the same session.
# =====================================================================
scripts <- c("R/01_load_clean.R", "R/02_eda.R", "R/03_split_recipes.R",
             "R/04_models_cv.R", "R/05_threshold_test.R", "R/06_bootstrap_interpret.R",
             "R/07_imbalance_experiments.R", "R/08_near_duplicate_check.R", "R/09_paired_comparison.R")
rscript <- file.path(R.home("bin"), "Rscript")
for (f in scripts) {
  t0 <- Sys.time()
  message("\n==== ", f, " ====")
  status <- system2(rscript, f)
  if (status != 0) stop(f, " failed")
  message(sprintf("==== %s finished in %.1f min", f,
                  as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
writeLines(capture.output(sessionInfo()), "output/sessionInfo.txt")
