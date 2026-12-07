# Predicting Corporate Bankruptcy from Financial Ratios

Rojhat Yiğit Demir · Supervised Machine Learning (Dr. Massimo Mannino) · University of Lucerne, Fall 2026

## Summary

This project predicts which listed Taiwanese firms will go bankrupt, using 95 financial ratios. Only 220 of 6,819 firms (3.2%) went bankrupt, so accuracy is not a useful measure: a model that predicts "solvent" for every firm is 97% accurate and catches no bankruptcies. I therefore compare the models by how many bankruptcies they catch and how many false alarms they produce.

Main results on the test set:

- The final model, gradient boosting (XGBoost), catches 47 of 64 bankrupt firms (73%), with 167 false alarms among 1,982 solvent firms. I chose this model with cross-validation, before using the test set.
- Boosting, random forest, balanced random forest and a simple ensemble perform about equally well. The differences between them are not statistically significant.
- These tree-based models rank firms better than logistic regression, Lasso, SVM and a single decision tree.
- A Lasso model with only two ratios (net income to total assets and net worth to assets) still reaches a ROC-AUC of 0.91.

## Research questions

1. Do flexible non-linear models predict bankruptcy better than linear models in the tradition of Altman (1968)?
2. How do the results change when a missed bankruptcy costs much more than a false alarm?

## Data

The data come from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5004D) (ID 572, CC BY 4.0). They cover Taiwanese firms from 1999 to 2009, and bankruptcy is defined by the rules of the Taiwan Stock Exchange. The data have no year variable, so a time-based split is not possible.

**Data cleaning.** I removed one constant column and two duplicated columns. I also found a scale problem: 24 ratio columns contain values between 0 and 1, but also values between 583,000 and 10¹⁰. These large values are linked to bankruptcy, so I did not delete them. For each affected ratio I created a flag for the large values. I set the large values to missing and filled them with the training median. Where at least 5% of firms were affected, I also added the logarithm of the large value.

## Method

- Stratified 70/30 split: 4,773 training firms (156 bankrupt) and 2,046 test firms (64 bankrupt).
- Stratified 10-fold cross-validation on the training set, with the same folds for all models.
- All preprocessing steps (imputation, transformation, scaling) are learned inside each fold to avoid data leakage.
- Models: logistic regression, Lasso, classification tree, random forest, balanced random forest, XGBoost, SVM with a radial kernel, and an ensemble (the mean probability of random forest, XGBoost and Lasso). A majority-class model is the baseline.
- **Decision threshold.** I assume that a missed bankruptcy costs 10 times more than a false alarm. For each model, I chose the threshold that minimises this expected cost on the cross-validation predictions. I also report results for cost ratios of 5:1 and 20:1.
- **Final model.** The final model is the one with the lowest cross-validated expected cost. I set this rule before looking at the test set, and I used the test set only once.
- **Uncertainty.** I report 95% confidence intervals from 2,000 stratified bootstrap samples of the test set.

## Results

| Model | Bankruptcies caught (of 64) | False alarms (of 1,982) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost (final model) | 47 | 167 | 0.941 | 0.460 |
| Ensemble | 43 | 114 | 0.945 | 0.400 |
| Random forest | 42 | 111 | 0.939 | 0.415 |
| Balanced random forest | 39 | 106 | 0.942 | 0.426 |
| Lasso (2 ratios) | 52 | 271 | 0.911 | 0.268 |
| SVM | 41 | 167 | 0.856 | 0.228 |
| Logistic regression | 31 | 62 | 0.870 | 0.258 |
| Classification tree | 39 | 240 | 0.762 | 0.278 |

![Test-set performance with bootstrap intervals](output/figures/fig08_bootstrap_ci.png)

**Does resampling help?** I also tested SMOTE and down-sampling, applied only inside the training folds. Neither lowered the expected cost by more than one standard error. They mainly increased the predicted probabilities, so a higher threshold was needed afterwards. This agrees with van den Goorbergh et al. (2022) and Carriero et al. (2025). Changing the threshold on the original data gives the same benefit and keeps the probabilities interpretable.

**Important predictors.** The models rely mostly on profitability (persistent EPS, net income to total assets), growth (net value growth), leverage (borrowing dependency) and liquidity (quick ratio). This is in line with Altman (1968) and Liang et al. (2016).

## Conclusions

1. Tree-based models rank firms better than linear models, but the data cannot separate the best tree-based models from each other.
2. The number of bankruptcies caught depends more on the cost ratio than on the algorithm. With a 20:1 cost ratio, even the random forest catches 50 of 64 bankrupt firms. The model mainly decides how many false alarms are needed to reach that number.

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
- Carriero, A., et al. (2025). The harms of class imbalance corrections for machine learning based prediction models: A simulation study. *Statistics in Medicine*, 44(3–4).
- Chen, C., Liaw, A., & Breiman, L. (2004). *Using random forest to learn imbalanced data* (Technical Report 666). UC Berkeley.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning with Applications in R* (2nd ed.). Springer.
- Liang, D., Lu, C.-C., Tsai, C.-F., & Shih, G.-A. (2016). Financial ratios and corporate governance indicators in bankruptcy prediction: A comprehensive study. *European Journal of Operational Research*, 252(2), 561–572.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9), 1525–1534.
