# =====================================================================
# 01_load_clean.R - read the UCI data, clean names, fix data problems
# Input : data/raw/data.csv  (UCI Taiwanese Bankruptcy Prediction, ID 572)
# Output: data/processed/bankruptcy_clean.rds
#         output/tables/variable_dictionary.csv, cleaning_log.csv
# All rules here are fixed in advance and use no estimated quantities,
# so applying them before the train/test split causes no leakage.
# Estimated steps (imputation, scaling) happen inside the recipes (03).
# =====================================================================
source("R/00_setup.R")

raw <- readr::read_csv("data/raw/data.csv", show_col_types = FALSE)
stopifnot(nrow(raw) == 6819, ncol(raw) == 96)

# ---- 1. Clean column names, keep a dictionary of the original names ----
dictionary <- tibble(original = trimws(names(raw)),
                     variable = clean_names_simple(names(raw)))
stopifnot(!anyDuplicated(dictionary$variable))
names(raw) <- dictionary$variable

# ---- 2. Outcome as a factor; "bankrupt" first = positive class ----
df <- raw |>
  mutate(bankrupt = factor(if_else(bankrupt == 1, "bankrupt", "solvent"),
                           levels = c("bankrupt", "solvent")))
predictors <- setdiff(names(df), "bankrupt")

cat("Missing values:", sum(is.na(df)), "\n")
cat("Duplicated rows:", sum(duplicated(df)), "\n")
print(count(df, bankrupt) |> mutate(share = n / sum(n)))

# ---- 3. Constant predictors (no information) ----
constant <- predictors[map_lgl(df[predictors], \(x) n_distinct(x) == 1)]

# ---- 4. Exact duplicate columns (keep the first of each pair) ----
dup_flag  <- duplicated(as.list(df[predictors]))
duplicate <- predictors[dup_flag]
duplicate_of <- map_chr(duplicate, \(v) {
  predictors[!dup_flag][map_lgl(df[predictors[!dup_flag]], \(x) identical(x, df[[v]]))][1]
})

df <- select(df, -all_of(c(constant, duplicate)))
predictors <- setdiff(names(df), "bankrupt")

# ---- 5. Mixed-scale values (two-part encoding) ----
# The ratios are normalised to [0, 1], but 24 columns also contain values of
# 10^5 to 10^10 (no value lies between 1 and 583,000). They are not plausible
# ratios, but they carry information: they are more frequent among bankrupt
# firms, and for some variables their size also separates the classes.
# Encoding, fixed in advance:
#   <var>             value if <= 1, otherwise NA (filled with the TRAINING
#                     median inside the recipes)
#   <var>_extreme     1 if the value is > 1, else 0
#   <var>_extreme_log log10(value) if > 1, else 0; only for variables where
#                     at least 5% of firms have such values
EXTREME_LOG_MIN_SHARE <- 0.05
extreme_vars  <- predictors[map_lgl(df[predictors], \(x) any(x > 1))]
extreme_n     <- map_int(df[extreme_vars], \(x) sum(x > 1))
extreme_share <- extreme_n / nrow(df)
log_vars      <- extreme_vars[extreme_share >= EXTREME_LOG_MIN_SHARE]

df <- df |>
  mutate(across(all_of(log_vars), \(x) if_else(x > 1, log10(x), 0), .names = "{.col}_extreme_log"),
         across(all_of(extreme_vars), \(x) as.integer(x > 1), .names = "{.col}_extreme"),
         across(all_of(extreme_vars), \(x) if_else(x > 1, NA_real_, x)))

# ---- 6. Log of all cleaning decisions (goes into the report) ----
cleaning_log <- bind_rows(
  tibble(step = "constant: dropped", variable = constant,
         detail = "single value in all firms"),
  tibble(step = "exact duplicate: dropped", variable = duplicate,
         detail = paste("identical to", duplicate_of)),
  tibble(step = "extreme values -> NA + flag", variable = extreme_vars,
         detail = paste0(extreme_n, " values > 1 (", round(100 * extreme_share, 1), "%)",
                         if_else(extreme_vars %in% log_vars, "; + log10 magnitude", "")))
)
print(cleaning_log, n = Inf)

save_table(dictionary, "variable_dictionary")
save_table(cleaning_log, "cleaning_log")
saveRDS(df, "data/processed/bankruptcy_clean.rds")

cat("\nClean data:", nrow(df), "firms,", ncol(df) - 1, "predictors (",
    length(extreme_vars), "flags and", length(log_vars), "log magnitudes added )\n")
