# =====================================================================
# 02_eda.R - descriptive analysis of the outcome and the predictors
# Input : data/processed/bankruptcy_clean.rds
# Output: output/figures/fig01-fig04, output/tables/table01-table04
# The EDA describes the full sample. Nothing here is used to choose
# variables for the models, so it does not leak test information.
# =====================================================================
source("R/00_setup.R")
df   <- readRDS("data/processed/bankruptcy_clean.rds")
dict <- readr::read_csv("output/tables/variable_dictionary.csv", show_col_types = FALSE)
label_of <- \(v) coalesce(dict$original[match(v, dict$variable)], v)

flag_vars <- grep("_extreme(_log)?$", names(df), value = TRUE)
ratio_vars <- setdiff(names(df), c("bankrupt", flag_vars, "liability_assets_flag"))

# ---- 1. Outcome ----
target_tab <- count(df, bankrupt) |> mutate(share = n / sum(n))
save_table(target_tab, "table01_outcome")

p_target <- ggplot(target_tab, aes(bankrupt, n, fill = bankrupt)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_text(aes(label = paste0(n, " (", scales::percent(share, 0.1), ")")), vjust = -0.4) +
  scale_fill_manual(values = CLASS_COLORS) +
  labs(title = "Only 3.2% of the 6,819 firms went bankrupt",
       x = NULL, y = "Number of firms")
save_fig(p_target, "fig01_outcome", width = 5, height = 4)

# ---- 2. Predictors by class: medians and univariate AUC ----
# Univariate AUC = probability that a random bankrupt firm has a HIGHER value
# than a random solvent firm (0.5 = no separation; far from 0.5 = strong).
uni_auc <- function(x, y) {
  ok <- !is.na(x); x <- x[ok]; y <- y[ok]
  r <- rank(x); n1 <- sum(y == "bankrupt"); n0 <- sum(y == "solvent")
  (sum(r[y == "bankrupt"]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

descriptives <- map_dfr(ratio_vars, \(v) {
  x <- df[[v]]; y <- df$bankrupt
  tibble(variable = v, label = label_of(v),
         n_missing = sum(is.na(x)),
         median_bankrupt = median(x[y == "bankrupt"], na.rm = TRUE),
         median_solvent  = median(x[y == "solvent"],  na.rm = TRUE),
         sd = sd(x, na.rm = TRUE),
         skewness = mean((x - mean(x, na.rm = TRUE))^3, na.rm = TRUE) / sd^3,
         auc = uni_auc(x, y))
}) |>
  mutate(separation = abs(auc - 0.5)) |>
  arrange(desc(separation))
save_table(descriptives, "table02_descriptives_all")
save_table(slice_head(descriptives, n = 15), "table02a_top15_univariate")

p_auc <- descriptives |>
  slice_head(n = 20) |>
  mutate(label = reorder(label, separation)) |>
  ggplot(aes(auc, label, color = auc > 0.5)) +
  geom_vline(xintercept = 0.5, linetype = "dashed") +
  geom_point(size = 2.5) +
  scale_color_manual(values = c(`TRUE` = CLASS_COLORS[["bankrupt"]], `FALSE` = "#2C3E50"),
                     labels = c(`TRUE` = "higher in bankrupt firms", `FALSE` = "lower in bankrupt firms"),
                     name = NULL) +
  labs(title = "Profitability and leverage ratios separate the classes best",
       subtitle = "Univariate AUC, 20 most separating ratios",
       x = "Univariate AUC", y = NULL) +
  theme(legend.position = "bottom", plot.title.position = "plot")
save_fig(p_auc, "fig02_univariate_auc", width = 8, height = 6)

# ---- 3. Key ratios by class (boxplots, central 98% of values shown) ----
key_vars <- slice_head(descriptives, n = 6)$variable
p_box <- df |>
  select(bankrupt, all_of(key_vars)) |>
  pivot_longer(-bankrupt, names_to = "variable", values_to = "value") |>
  group_by(variable) |>
  filter(between(value, quantile(value, 0.01, na.rm = TRUE),
                 quantile(value, 0.99, na.rm = TRUE))) |>
  ungroup() |>
  mutate(variable = wrap_label(label_of(variable), 30)) |>
  ggplot(aes(bankrupt, value, fill = bankrupt)) +
  geom_boxplot(outlier.size = 0.4, show.legend = FALSE) +
  facet_wrap(~ variable, scales = "free_y") +
  scale_fill_manual(values = CLASS_COLORS) +
  labs(title = "Bankrupt firms are clearly less profitable",
       subtitle = "Six most separating ratios; values between the 1st and 99th percentile",
       x = NULL, y = NULL)
save_fig(p_box, "fig03_key_ratios_boxplots", width = 9, height = 6)

# ---- 4. Correlation structure ----
cor_mat <- cor(df[ratio_vars], use = "pairwise.complete.obs")
ord <- hclust(as.dist(1 - abs(cor_mat)))$order
cor_long <- as_tibble(cor_mat[ord, ord], rownames = "v1") |>
  pivot_longer(-v1, names_to = "v2", values_to = "r") |>
  mutate(v1 = factor(v1, levels = ratio_vars[ord]), v2 = factor(v2, levels = ratio_vars[ord]))
p_cor <- ggplot(cor_long, aes(v1, v2, fill = r)) +
  geom_tile() +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", limits = c(-1, 1)) +
  labs(title = "Blocks of strongly correlated ratios",
       subtitle = "Pearson correlation, variables ordered by hierarchical clustering",
       x = NULL, y = NULL) +
  theme(axis.text = element_blank(), panel.grid = element_blank())
save_fig(p_cor, "fig04_correlation_heatmap", width = 7, height = 6.5)

high_cor <- as_tibble(as.table(cor_mat), .name_repair = ~ c("v1", "v2", "r")) |>
  filter(as.character(v1) < as.character(v2), abs(r) > 0.95) |>
  arrange(desc(abs(r)))
save_table(high_cor, "table03_high_correlations")
cat("Pairs with |r| > 0.95:", nrow(high_cor), "\n")

# ---- 5. Extreme-value flags and bankruptcy ----
flag_tab <- map_dfr(grep("_extreme$", names(df), value = TRUE), \(f) {
  x <- df[[f]]
  tibble(variable = sub("_extreme$", "", f), label = label_of(sub("_extreme$", "", f)),
         n_extreme = sum(x == 1), share_extreme = mean(x == 1),
         bankrupt_rate_extreme = mean(df$bankrupt[x == 1] == "bankrupt"),
         bankrupt_rate_other   = mean(df$bankrupt[x == 0] == "bankrupt"))
}) |> arrange(desc(n_extreme))
save_table(flag_tab, "table04_extreme_flags")
print(flag_tab, n = 10)
