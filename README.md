# Predicting Corporate Bankruptcy from Financial Ratios

Rojhat Yiğit Demir · Supervised Machine Learning (Dr. Massimo Mannino) · University of Lucerne, Fall 2026

## Summary

This project predicts which listed Taiwanese firms will go bankrupt, using 95 financial ratios. Only 220 of 6,819 firm records (3.2%) are bankruptcies, so accuracy is not a useful measure: a model that predicts "solvent" for every firm is 97% accurate and catches no bankruptcies. I therefore compare the models by how many bankruptcies they catch and how many false alarms they produce.

Main results on the test set:

- The final model, gradient boosting (XGBoost), catches 52 of 64 bankrupt firms (81%) on the test set, with 183 false alarms among 1,982 solvent firms. In other words, reviewing about 11% of all firms finds four out of five future bankruptcies. I chose this model with cross-validation, before using the test set.
- Boosting and random forest perform about equally well in cross-validation; the difference between them is much smaller than one standard error.
- Both have a lower expected cost than logistic regression, Lasso, SVM and a single decision tree.
- A Lasso model with only two ratios (net income to total assets and net worth to assets) still reaches a cross-validated ROC-AUC of 0.92.

## Research questions

1. Do flexible non-linear models predict bankruptcy better than linear models in the tradition of Altman (1968)?
2. How do the results change when a missed bankruptcy costs much more than a false alarm?

## Data

The data come from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5004D) (ID 572, CC BY 4.0). They cover Taiwanese firms from 1999 to 2009, and bankruptcy is defined by the rules of the Taiwan Stock Exchange. The data have no year variable and no firm identifier, so a time-based or firm-based split is not possible. With about 620 records per year, close to the number of listed firms, a record is most likely one firm in one year.

**Data cleaning.** I removed one constant column and two duplicated columns. I also found a scale problem: 24 ratio columns contain values between 0 and 1, but also values between 583,000 and 10¹⁰. These large values are linked to bankruptcy, so I did not delete them. For each affected ratio I created a flag for the large values. I set the large values to missing and filled them with the training median. Where at least 5% of firms were affected, I also added the logarithm of the large value.

## Method

- Stratified 70/30 split: 4,773 training firms (156 bankrupt) and 2,046 test firms (64 bankrupt).
- Stratified 10-fold cross-validation on the training set, with the same folds for all models.
- All preprocessing steps (imputation, transformation, scaling) are learned inside each fold to avoid data leakage.
- Models: logistic regression, Lasso, classification tree, random forest, XGBoost and an SVM with a radial kernel. A majority-class model is the baseline.
- **Decision threshold.** I assume that a missed bankruptcy costs 10 times more than a false alarm. For each model, I chose the threshold that minimises this expected cost on the cross-validation predictions. I also report results for cost ratios of 5:1 and 20:1.
- **Model comparison and final model.** All models are compared with cross-validation. The final model is the one with the lowest cross-validated expected cost. I set this rule before looking at the test set, and the test set is used only to evaluate this one model.
- **Uncertainty and calibration.** For the final model I report 95% intervals from 2,000 stratified bootstrap samples of the test set, the Brier score and a calibration plot.

## Results

Cross-validation on the training set (mean over 10 folds):

| Model | Expected cost per firm (± 1 SE) | Bankruptcies caught | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost (final model) | 0.136 ± 0.018 | 83% | 0.940 | 0.451 |
| Random forest | 0.140 ± 0.018 | 72% | 0.933 | 0.426 |
| Logistic regression | 0.168 ± 0.022 | 57% | 0.878 | 0.377 |
| SVM | 0.175 ± 0.013 | 66% | 0.901 | 0.350 |
| Lasso (2 ratios) | 0.186 ± 0.018 | 68% | 0.922 | 0.327 |
| Classification tree | 0.199 ± 0.015 | 61% | 0.785 | 0.315 |
| Baseline (no firm flagged) | 0.327 | 0% | 0.500 | 0.033 |

![Cross-validated comparison](output/figures/fig06_cv_comparison.png)

Final model on the test set (used once), with 95% bootstrap intervals:

| Measure | Value | 95% interval |
| :--- | :---: | :---: |
| Bankruptcies caught | 52 of 64 (81%) | 72% to 91% |
| Precision | 0.22 | 0.19 to 0.26 |
| ROC-AUC | 0.942 | 0.918 to 0.964 |
| PR-AUC | 0.462 | 0.349 to 0.579 |
| Brier score | 0.022 (base-rate model: 0.030) | 0.019 to 0.025 |

The predicted probabilities are well calibrated for the riskiest firms but too low for moderately risky firms. This is why the cost-minimising threshold (0.045) is lower than the theoretical value of 0.09.

**Does resampling help?** I also tested SMOTE and down-sampling, applied only inside the training folds. Neither lowered the expected cost by more than one standard error. They mainly increased the predicted probabilities, so a higher threshold was needed afterwards. This agrees with Elkan (2001) and van den Goorbergh et al. (2022). Changing the threshold on the original data gives the same benefit and keeps the probabilities interpretable.

**Important predictors.** The models rely mostly on profitability (persistent EPS, net income to total assets), growth (net value growth), leverage (borrowing dependency) and liquidity (quick ratio). This is in line with Altman (1968) and Liang et al. (2016).

## Conclusions

1. Boosting and random forest beat the linear models, the SVM and a single tree, in line with Barboza et al. (2017). The data cannot separate boosting from random forest.
2. The number of bankruptcies caught depends strongly on the cost ratio. For the final model, a 5:1 ratio catches 36 of 64 bankrupt firms, 10:1 catches 52 and 20:1 catches 54. Choosing the cost ratio is a business decision that matters as much as choosing the algorithm.

## Limitations

- The data have no time variable, so this is not an out-of-time test.
- The results come from one market and one period.
- The 10:1 cost ratio is an assumption.
- The source of the large ratio values is unknown.

## How to run

Open `Taiwan-10K-Bankruptcy.Rproj` in RStudio and run:

```r
source("run_all.R")
```

The full analysis takes about 30 to 60 minutes. Missing packages are installed automatically. Figures are saved in `output/figures/` and tables in `output/tables/`.

```text
R/            analysis scripts (01 cleaning to 07 resampling experiments)
data/raw/     UCI data (unchanged)
output/       figures and tables
report/       report (Quarto)
slides/       presentation (Quarto)
LEXALPHA.md   how this project continues
```

## References

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance*, 23(4), 589–609.
- Elkan, C. (2001). The foundations of cost-sensitive learning. In *Proceedings of IJCAI 2001* (pp. 973–978).
- Barboza, F., Kimura, H., & Altman, E. (2017). Machine learning models and bankruptcy prediction. *Expert Systems with Applications*, 83, 405–417.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning with Applications in R* (2nd ed.). Springer.
- Liang, D., Lu, C.-C., Tsai, C.-F., & Shih, G.-A. (2016). Financial ratios and corporate governance indicators in bankruptcy prediction: A comprehensive study. *European Journal of Operational Research*, 252(2), 561–572.
- Ohlson, J. A. (1980). Financial ratios and the probabilistic prediction of bankruptcy. *Journal of Accounting Research*, 18(1), 109–131.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9), 1525–1534.
