# 🏦 Predicting Corporate Bankruptcy from Financial Ratios
![R](https://img.shields.io/badge/R-276DC3?style=for-the-badge&logo=r&logoColor=white)
![tidymodels](https://img.shields.io/badge/tidymodels-1a162d?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge)
![Credit Risk](https://img.shields.io/badge/Credit_Risk-005571?style=for-the-badge)

**Regularized, tree-based and kernel classifiers compared on 6,819 Taiwanese listed firms**

Rojhat Yiğit Demir · Supervised Machine Learning (Dr. Massimo Mannino) · University of Lucerne, Fall 2026

---

## 📌 Executive Summary

Only 220 of the 6,819 firms in this dataset (3.2%) went bankrupt. A model that calls every firm "solvent" is right 97% of the time and useless for a lender, so I treated this as a decision problem and not as an accuracy contest. Every model is judged by how many future bankruptcies it catches and by how many false alarms it costs to catch them.

The main results:

* **Gradient boosting (XGBoost)** had the lowest cross-validated expected cost and became the final model. I chose it on the training data before touching the test set.
* On the untouched test set it flags **47 of the 64 bankrupt firms (73%)**, at the cost of 167 false alarms among 1,982 solvent firms. If an analyst only reviews the riskiest 10% of firms, the list still contains **73% of all later bankruptcies**.
* Boosting, random forest, balanced random forest and a simple ensemble are statistically **indistinguishable** on the test set (95% bootstrap intervals). All four rank firms better than logistic regression, Lasso, SVM and a single tree (higher PR-AUC). For boosting, I tested this gap with a paired bootstrap, and it is statistically reliable.
* A Lasso with only **two ratios** (net income to total assets, net worth to assets) still reaches a test ROC-AUC of 0.91. Altman's (1968) idea that profitability and solvency carry most of the signal still works here.
* The data contain a **hidden scale problem**. In 24 ratio columns, values between 0 and 1 are mixed with values of 10⁵ to 10¹⁰. I did not delete them, because they turned out to be predictive (Section 3).

---

## 🏛️ 1. Motivation and Research Questions

I come from cross-border legal work in FinTech. For a creditor, insolvency usually becomes visible when it is already a legal process. Early warning from financial statements is the step before that. Since Altman's Z-score (1968), the standard tool has been a linear model on a handful of ratios. Liang et al. (2016) show on Taiwanese data that solvency and profitability ratios are the strongest predictors.

* **RQ1:** Do flexible non-linear methods (random forest, boosting, SVM) predict bankruptcy better than linear benchmarks?
* **RQ2:** How do the answers change when the rare bankrupt firms are the cases that matter most, that is, when a missed bankruptcy costs much more than a false alarm?

---

## 🗂️ 2. Data

[Taiwanese Bankruptcy Prediction](https://doi.org/10.24432/C5004D), UCI Machine Learning Repository (ID 572), CC BY 4.0.

* Taiwan Economic Journal, 1999–2009. Bankruptcy is defined by the business regulations of the Taiwan Stock Exchange.
* 6,819 firms, 95 financial ratios (profitability, leverage, liquidity, cash flow, turnover, growth), no missing values.
* There is no year variable, so a time-based split is not possible. This is the main limitation (Section 7).

---

## 🧹 3. Data Cleaning: the Hidden Scale Problem

The UCI page lists no missing values, and that is correct. There are no duplicated rows either. But when I went through the columns one by one, I found three problems.

1. `Net Income Flag` has the same value for every firm, so I dropped it.
2. Two pairs of columns are exact copies under different names, so I kept one of each.
3. **Mixed scales.** Most ratios are normalised to [0, 1], but 24 columns also contain values between 583,000 and 10¹⁰, with nothing in between. In `Total Asset Growth Rate`, 88% of firms have such a value.

The large values are not plausible ratios, but they are not noise either. Firms with an extreme `Total Asset Growth Rate` went bankrupt at 3.5%, against 1.0% for the rest, and inside the extreme group the size of the value still separates the classes. I therefore used a two-part encoding, fixed before any modelling:

| New variable | Content |
| :--- | :--- |
| `<ratio>` | the value if ≤ 1, otherwise missing (filled with the **training** median inside each CV fold) |
| `<ratio>_extreme` | 1 if the value is > 1, else 0 |
| `<ratio>_extreme_log` | log₁₀ of the value if > 1, else 0 (only where ≥ 5% of firms are affected) |

![Key ratios by class](output/figures/fig03_key_ratios_boxplots.png)

**Graph comment:** The six ratios that separate the classes best are mostly profitability measures (persistent EPS, net income to total assets, retained earnings to total assets). Bankrupt firms sit clearly lower on every one of them. The ratios are also highly redundant: 28 pairs have |r| > 0.95. Plain logistic regression struggles with that, so Lasso is my main linear benchmark.

---

## ⚙️ 4. Methodology

### 4.1 Validation design

* Stratified **70/30 split**: 4,773 training firms (156 bankrupt) and 2,046 test firms (64 bankrupt).
* Stratified **10-fold cross-validation** on the training set, with the **same folds for every model**.
* Imputation, Yeo-Johnson transformation and standardisation are learned inside each fold through `recipes`, so nothing from the assessment fold or the test set leaks into training.
* The test set is used **once**, at the end.

### 4.2 Models

| Model | Tuned by CV |
| :--- | :--- |
| Majority-class baseline | – |
| Logistic regression (after a correlation filter) | – |
| Lasso logistic regression | λ, one-standard-error rule |
| Classification tree | cost-complexity α, one-standard-error rule |
| Random forest | `mtry`, `min_n` |
| Balanced random forest (Chen, Liaw & Breiman, 2004) | `mtry`, `min_n` |
| Gradient boosting (XGBoost) | number of trees, depth, learning rate |
| SVM with radial kernel | cost, σ |
| Ensemble: mean probability of RF, boosting and Lasso | fixed in advance |

### 4.3 From probability to decision

A missed bankruptcy is far more expensive for a creditor than reviewing a healthy firm. I set the cost ratio at **10 : 1** and chose each model's threshold to minimise expected cost on its **out-of-fold** predictions. Ratios of 5 : 1 and 20 : 1 are reported as a sensitivity check. The final model is the one with the lowest cross-validated expected cost. I fixed this rule before looking at any test result.

I also report the **share of bankruptcies in the riskiest 10% of firms**. This is the most practical number for a credit team with a limited review budget.

---

## 📊 5. Results

### 5.1 Cross-validation (training data)

| Model | CV ROC-AUC | CV PR-AUC | Expected cost | Bankruptcies caught | Caught in top 10% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient boosting** | **0.939** | 0.457 | **0.132** | **82%** | **80%** |
| Balanced random forest | 0.932 | 0.458 | 0.135 | 73% | 76% |
| Ensemble | – | – | 0.136 | 74% | 76% |
| Random forest | 0.933 | 0.426 | 0.141 | 72% | 75% |
| Logistic regression | 0.878 | 0.377 | 0.169 | 56% | 65% |
| SVM | 0.901 | 0.350 | 0.178 | 72% | 70% |
| Lasso (2 ratios) | 0.922 | 0.327 | 0.193 | 82% | 71% |
| Classification tree | 0.785 | 0.315 | 0.199 | 61% | 61% |
| Baseline | 0.500 | 0.033 | 0.327 | 0% | 10% |

Expected cost is per firm, with a miss = 10 and a false alarm = 1.

### 5.2 Test set (used once)

| Model | Caught (of 64) | False alarms (of 1,982) | ROC-AUC | PR-AUC | Caught in top 10% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient boosting (final)** | **47** | 167 | 0.941 | **0.460** | 73% |
| Ensemble | 43 | 114 | 0.945 | 0.400 | 77% |
| Random forest | 42 | 111 | 0.939 | 0.415 | 72% |
| Balanced random forest | 39 | 106 | 0.942 | 0.426 | 73% |
| Lasso (2 ratios) | 52 | 271 | 0.911 | 0.268 | 66% |
| SVM | 41 | 167 | 0.856 | 0.228 | 64% |
| Logistic regression | 31 | 62 | 0.870 | 0.258 | 70% |
| Classification tree | 39 | 240 | 0.762 | 0.278 | 54% |

![Bootstrap intervals](output/figures/fig08_bootstrap_ci.png)

**Graph comment:** With only 64 bankrupt firms in the test set, single numbers move a lot. The 95% bootstrap intervals of the four tree ensembles overlap almost completely. In paired bootstrap comparisons, boosting is reliably better than Lasso, logistic regression, SVM and the single tree on PR-AUC and ROC-AUC. It is not reliably better than random forest, balanced random forest or the ensemble.

### 5.3 Can we catch more bankruptcies?

Many published models on this dataset balance the classes with SMOTE before training. I tested three resampling methods: SMOTE, down-sampling and a balanced bootstrap per tree. Each one was applied **only inside the training folds**, so the assessment folds keep the real 3% bankruptcy rate.

| Model | Resampling | CV expected cost (± 1 SE) | Bankruptcies caught | Threshold |
| :--- | :--- | :---: | :---: | :---: |
| Gradient boosting | none | 0.132 ± 0.019 | 82% | 0.04 |
| Gradient boosting | down-sampling | 0.128 ± 0.012 | 81% | 0.36 |
| Gradient boosting | SMOTE | 0.148 ± 0.014 | 82% | 0.07 |
| Random forest | none | 0.141 ± 0.018 | 72% | 0.13 |
| Random forest | balanced bootstrap | 0.135 ± 0.015 | 73% | 0.67 |
| Random forest | down-sampling | 0.141 ± 0.016 | 73% | 0.45 |
| Random forest | SMOTE | 0.131 ± 0.017 | 75% | 0.32 |

![Resampling experiments](output/figures/fig12_imbalance_experiments.png)

**Graph comment:** No resampling method lowers the expected cost by more than one standard error. What changes is the threshold: after down-sampling, boosting needs a cut-off of 0.36 instead of 0.04, because the predicted probabilities are inflated. Moving the threshold on the original data does the same job and keeps the probabilities interpretable. This is what van den Goorbergh et al. (2022) and Carriero et al. (2025) find in medical risk models. With Lasso, SMOTE made the classes almost separable and the optimiser stopped converging, which is another warning sign.

### 5.4 What drives the predictions?

![Boosting importance](output/figures/fig10b_boost_importance.png)

Boosting relies most on net value growth, persistent EPS, borrowing dependency, the interest rate on debt and the quick ratio. In plain terms these are growth, profitability, leverage and liquidity, the same families that Altman and Liang et al. point to. The Lasso, under the one-standard-error rule, keeps only net income to total assets and net worth to assets.

---

## 💡 6. Answers to the Research Questions

**RQ1.** Yes, but with a qualification. Tree ensembles beat the linear benchmarks on ranking quality (PR-AUC 0.40–0.46 against 0.26–0.27). Among the ensembles themselves, the data cannot pick a clear winner.

**RQ2.** Once the cost of a miss is built into the threshold, the number of bankruptcies caught is driven mostly by **the cost ratio, not the algorithm**. At 20 : 1, even the plain random forest catches 50 of 64 bankrupt firms. The model decides how cheaply those catches come. The business question is therefore how expensive a missed default really is.

---

## ⚠️ 7. Limitations

* **No time dimension.** Firms from 1999 to 2009 are mixed randomly, so the model may learn from "future" firms. A real early-warning system needs an out-of-time test.
* **One market, one period.** Whether these patterns transfer to Swiss or Turkish firms is an open question. It is the next step of this project.
* **The 10 : 1 cost ratio is an assumption.** In practice it should come from exposure and loss given default.
* **The origin of the mixed-scale values is unknown.** The encoding is transparent and fixed in advance, but it cannot fix a data-entry problem at the source.

---

## 🧭 8. Next Step: LexAlpha

This repository is the first module of **LexAlpha**, a counterparty risk engine I am building that combines financial statements with legal signals (enforcement, concordat, restructuring). See [LEXALPHA.md](LEXALPHA.md).

---

## ▶️ 9. How to Run

```r
# Open Taiwan-10K-Bankruptcy.Rproj in RStudio, then:
source("run_all.R")
```

| Mode | Command | Time |
| :--- | :--- | :--- |
| Full analysis | `Rscript run_all.R` | about 40 minutes on a laptop |
| Quick check | `QUICK=1 Rscript run_all.R` | about 6 minutes (5 folds, small grids) |

Missing packages are installed on the first run. All figures go to `output/figures/` and all tables to `output/tables/`.

---

## 📁 10. Repository Structure

```text
📂 Taiwan-10K-Bankruptcy/
├── 📄 run_all.R                    # runs the full pipeline in order
├── 📁 R/
│   ├── 00_setup.R                  # packages, seed, cost ratio, final-model rule
│   ├── utils.R                     # threshold, cost and recall-at-budget functions
│   ├── 01_load_clean.R             # cleaning + two-part encoding
│   ├── 02_eda.R                    # descriptive analysis
│   ├── 03_split_recipes.R          # split, CV folds, recipes
│   ├── 04_models_cv.R              # 8 models + baseline, tuning
│   ├── 05_threshold_test.R         # threshold, final model, test evaluation
│   ├── 06_bootstrap_interpret.R    # bootstrap CIs, coefficients, importance
│   └── 07_imbalance_experiments.R  # SMOTE / down-sampling vs. threshold moving
├── 📁 data/raw/                    # UCI data, CC BY 4.0 (not modified)
├── 📁 output/figures/              # all figures
├── 📁 output/tables/               # all tables (CSV)
├── 📁 report/                      # final report (Quarto)
├── 📁 slides/                      # presentation (Quarto, revealjs)
└── 📄 LEXALPHA.md                  # how this project feeds LexAlpha
```

---

## 📚 References

* Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance*, 23(4), 589–609.
* Carriero, A., et al. (2025). The harms of class imbalance corrections for machine learning based prediction models: A simulation study. *Statistics in Medicine*, 44(3–4).
* Chen, C., Liaw, A., & Breiman, L. (2004). *Using random forest to learn imbalanced data* (Technical Report 666). UC Berkeley.
* James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning with Applications in R* (2nd ed.). Springer.
* Liang, D., Lu, C.-C., Tsai, C.-F., & Shih, G.-A. (2016). Financial ratios and corporate governance indicators in bankruptcy prediction: A comprehensive study. *European Journal of Operational Research*, 252(2), 561–572.
* van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9), 1525–1534.
