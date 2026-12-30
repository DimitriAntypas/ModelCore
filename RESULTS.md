# ModelCore evaluation

**Recorded regression run:** 28 December 2026. The new corporate bankruptcy benchmark is implemented but not yet independently executed on the official data; no performance figures are claimed for it.

## Executive results

| Experiment | Real records | Holdout | Selected parameter | NumPy result | Reference |
|---|---:|---:|---|---:|---:|
| Corporate bankruptcy KNN | 6,819 | 1,364 planned | Pending | Pending average precision | Pending |
| Property ridge | 414 | 128 | L2 = 0.001 | 0.621 R² | 0.621 |
| Credit default logistic | 30,000 | 6,000 | L2 = 0.01 | 0.704 ROC-AUC | 0.704 |

All 18 independent unit tests passed. The previous benchmark completed in 15.88 seconds locally, including data parsing, parameter selection, refitting, metrics and bootstrap (but excluding downloads and figure rendering). The project is designed to demonstrate model mathematics and reproducible validation, not to outperform mature library implementations of the same objectives.

![Holdout finance evaluation](finance_evaluation.png)

## 1. K-nearest neighbors — corporate bankruptcy classification

The UCI Taiwanese Bankruptcy Prediction data contain 6,819 historical observations, 95 financial indicators and 220 positive labels. The planned stratified 80/20 split and five training-only folds select k by average precision rather than accuracy. Standardization is fit within each fold. The neighbor fraction is a risk score, not a calibrated bankruptcy probability. Compare with a prevalence-only baseline and matched scikit-learn KNN; report ROC-AUC, average precision, Brier score, precision and recall at an illustrative threshold, and descriptive bootstrap uncertainty.

The official data have not been executed in this revision yet. Run the full finance workflow to obtain actual metrics and the bankruptcy evaluation plot. Firm identifiers and dates are unavailable in the released table; a random split cannot establish out-of-time or firm-level generalization.

## 2. Property valuation — expanding-window validation

414 historical transactions, 5 property/location predictors. The model trains on 286 observations in the first nine distinct transaction-month groups and retains all 128 observations in the final three groups for out-of-time evaluation. Four earlier expanding-window folds select the regularization strength by RMSE. Value units are 10,000 NTD per ping, not USD.

| Metric | Training-mean baseline | NumPy ridge | scikit-learn ridge |
|---|---:|---:|---:|
| R² | -0.004 | 0.621 | 0.621 |
| RMSE | 13.240 | 8.139 | 8.139 |
| MAE | 10.856 | 5.588 | 5.588 |

RMSE is 38.5% lower than the training-mean baseline. The fixed-model holdout-row bootstrap 95% percentile interval is [6.20, 9.80] in the original target units (250 resamples). The maximum absolute prediction difference from matching Ridge is 3.76e-07 target units. Residual dispersion and larger errors on high-value observations show that location and size proxies do not capture all pricing effects.

## 3. Credit default — probability estimation

30,000 historical credit-card observations; 19 account/payment-history features, no record ID or demographic variables. The stratified training set contains 24,000 rows; the holdout contains 6,000 rows, of which 1,327 (22.12%) are defaults. The penalty is selected by five-fold training log loss. This is a cross-sectional experiment, not a time-series backtest.

| Metric | Prior-only baseline | NumPy logistic | scikit-learn logistic |
|---|---:|---:|---:|
| ROC-AUC | 0.500 | 0.704 | 0.704 |
| Average precision | 0.221 | 0.489 | 0.489 |
| Brier score (lower better) | 0.172 | 0.148 | 0.148 |
| Log loss (lower better) | 0.528 | 0.472 | 0.472 |
| Accuracy | 0.779 | 0.805 | 0.805 |
| Balanced accuracy | 0.500 | 0.593 | 0.593 |
| Macro-F1 | 0.438 | 0.606 | 0.606 |
| Precision at 0.5 | 0.000 | 0.696 | 0.696 |
| Recall at 0.5 | 0.000 | 0.213 | 0.213 |

ROC-AUC is 0.704 (descriptive 95% fixed-model row bootstrap interval [0.685, 0.724]); average precision is 0.489 vs. default prevalence of 0.221. Brier score is 14.3% lower than the training-prior probability baseline. Maximum discrepancy from scikit-learn logistic probabilities is 2.16e-07, demonstrating numerical parity.

The accuracy alone is misleading because defaults are a minority: the 0.5 threshold detects only 21.3% of actual defaults. A threshold or decision policy would require separate validation and cost/fairness analysis. This is not a validated credit decision model.

![Optimization and calibration diagnostics](optimization_diagnostics.png)

## Optimization diagnostics

| Model | Final iterations | Gradient norm | Stop condition |
|---|---:|---:|---|
| Ridge | 71 | 7.96e-08 | Gradient tolerance |
| Logistic | 335 | 9.69e-09 | Gradient tolerance |

All reported candidate folds converged. The plot uses the objective value minus the final accepted objective on a logarithmic scale (floored at 1e-15); it is a convergence diagnostic, not a statistical error bound.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python datasets.py
python benchmark.py --report out/results.json --plots --plot-dir out
```

The checked-in [metrics.json](metrics.json) contains full CV fold scores, all holdout metrics, optimizer diagnostics and original source spreadsheet hashes.

Local environment: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0; numerical-library thread count 1. Timings vary by machine.

## Limitations

- The portfolio uses one held-out partition per dataset; descriptive bootstrap intervals do not account for model training, hyperparameter selection or geographic/time dependence.
- The credit study uses historical observations from a single population/time period; no modern or out-of-time credit validation, fairness/deployment review, economic cost matrix or external calibration study is claimed.
- The property data cover one locality, a small historical sample and limited explanatory factors.
- Matched-reference parity is not evidence that custom code is generally faster, better or more production-ready than scikit-learn.
- Original assignment datasets and results are archived separately. No official competition scores or professional investment outcomes are claimed.
