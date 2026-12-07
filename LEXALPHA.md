# 🧭 From this project to LexAlpha

This repository started as my final project for Supervised Machine Learning at the University of Lucerne. I built it so that it can also become the first module of **LexAlpha**, a counterparty risk engine I am developing: a tool that tells a lender, an investor or a compliance team which counterparties are drifting towards default before it shows up in a court file.

My background is in law (Istanbul Bar, cross-border and FinTech work), so I look at insolvency from two sides. The financial statements show the deterioration, and the legal process (enforcement, restructuring, concordat) shows when it becomes a problem for creditors. LexAlpha should connect the two.

## What carries over from this project

| Building block | In this project | What LexAlpha needs |
| :--- | :--- | :--- |
| Target | Bankruptcy under Taiwan Stock Exchange rules | Default, NPL classification or restructuring, depending on the user |
| Features | 95 normalised ratios, one period | Financial statements over time, market data, legal events (enforcement, court filings) |
| Validation | Random stratified split | Out-of-time validation: train on year t, test on t+1 |
| Decision rule | Cost-based threshold (miss = 10, false alarm = 1) | Costs from exposure and loss given default, set per client |
| Output | Probability + class | Calibrated PD, rating buckets and the reasons behind each score |
| Data quality | Two-part encoding of corrupted ratios | An automatic validation layer before any scoring |

## Code I will reuse directly

* `R/utils.R`: cost-based threshold selection, recall within a fixed review budget, and all evaluation metrics at a given threshold.
* The two-part encoding of corrupted ratios in `R/01_load_clean.R` (flag + imputed value + log magnitude).
* The stratified bootstrap comparison in `R/06_bootstrap_interpret.R`, which matters whenever there are only a few dozen defaults in a test set.

## Open questions

1. Which data source covers Swiss and Turkish counterparties over time (Refinitiv or Bloomberg fundamentals, or court and enforcement records)?
2. Does a model trained on Taiwanese ratios transfer to Borsa Istanbul firms, or does each market need its own model? I plan to test this with Turkish data, using concordat filings and the close-watch market as labels.
3. How should legal signals, such as enforcement proceedings or concordat applications, enter the model as features?
