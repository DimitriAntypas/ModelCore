# ModelCore evaluation

**Recorded full-data run:** 30 December 2026. [GitHub Actions validation](https://github.com/DimitriAntypas/ModelCore/actions/runs/52766248365) reproduced all three historical financial experiments on their official datasets. The full report and bankruptcy curve coordinates are checked into [metrics.json](metrics.json); figures are stored in the repository.

## Executive results

| Experiment | Real records | Holdout | Selected parameter | NumPy result | Reference |
|---|---:|---:|---|---:|---:|
| Corporate bankruptcy KNN | 6,819 | 1,364 | k = 51 | 0.921 ROC-AUC; 0.362 average precision | Exact parity |
| Property ridge | 414 | 128 | L2 = 0.001 | 0.621 R² | 0.621 |
| Credit default logistic | 30,000 | 6,000 | L2 = 0.01 | 0.704 ROC-AUC | 0.704 |

All 23 unit tests passed. The recorded full benchmark completed in 27.29 seconds on GitHub Actions, including data parsing, parameter selection, refitting, metrics and bootstrap (but excluding downloads and figure rendering). The project is designed to demonstrate model mathematics and reproducible validation, not to outperform mature library implementations of the same objectives.

![Holdout finance evaluation](finance_evaluation.png)

## 1. K-nearest neighbors — corporate bankruptcy classification

The UCI Taiwanese Bankruptcy Prediction data contain 6,819 historical observations, 95 financial indicators and 220 positive labels. A stratified 80/20 split yields 5,455 training and 1,364 holdout observations (44 bankruptcies). Five training-only folds select k by mean average precision. Standardization is fit within each fold.

| k | Mean CV average precision | Fold SD |
|---:|---:|---:|
| 3 | 0.1694 | 0.0137 |
| 5 | 0.2339 | 0.0251 |
| 9 | 0.2635 | 0.0232 |
| 15 | 0.2834 | 0.0159 |
| 25 | 0.3242 | 0.0199 |
| 51 | 0.3446 | 0.0288 |

The best candidate was k = 51, the upper boundary of the tested grid; this is not proof of a global optimum.

| Holdout metric | Prevalence baseline | NumPy KNN | scikit-learn KNN |
|---|---:|---:|---:|
| ROC-AUC | 0.5000 | 0.9208 | 0.9208 |
| Average precision | 0.0323 | 0.3617 | 0.3617 |
| Brier score (lower better) | 0.0312 | 0.0255 | 0.0255 |
| Log loss (lower better) | 0.1425 | 0.1141 | 0.1141 |
| Accuracy | 0.9677 | 0.9677 | 0.9677 |
| Balanced accuracy | 0.5000 | 0.5000 | 0.5000 |
| Macro-F1 | 0.4918 | 0.4918 | 0.4918 |
| Precision at 0.5 | 0.0000 | 0.0000 | 0.0000 |
| Recall at 0.5 | 0.0000 | 0.0000 | 0.0000 |

Average precision is 11.2 times the prevalence-only baseline. The descriptive fixed-model holdout bootstrap 95% percentile interval for average precision is [0.231, 0.506] (250 resamples). Maximum absolute probability difference from the reference estimator is 0.0; predicted labels agree exactly.

![KNN training-fold model selection](bankruptcy_cv.svg)

**Important limitation:** at threshold 0.5 the model predicts no bankruptcies (0 of 44 detected; balanced accuracy 0.5). Raw accuracy therefore equals the naive baseline. Neighbor-vote fractions provide a risk-ranking score, not necessarily calibrated probabilities. The extension below selects thresholds on training data only using hypothetical relative costs. Deployment would still require calibration, real economic cost inputs and fresh external validation. No threshold was optimized on the holdout.

Firm identifiers and dates are unavailable in the released table; a random split cannot establish out-of-time or firm-level generalization. The ROC and precision–recall curves below are drawn from the measured holdout curve coordinates. The matched reference predictions coincide exactly.

![Corporate bankruptcy ROC and precision–recall curves](bankruptcy_evaluation.svg)

### Cost-sensitive decision extension

The five-fold out-of-fold training scores select each cost-minimizing threshold before the holdout is scored. One false alarm costs one normalized unit and a missed bankruptcy costs r units. The primary illustrative ratio is 20:1, fixed before this extension's results were available. KNN and its hyperparameter grid are unchanged.

| Missed / false-alarm cost ratio | Selected threshold | Detected | Missed | False alarms | Recall | Precision | Selected cost | Default cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | 29.41% | 8 | 36 | 7 | 18.2% | 53.3% | 43 | 44 |
| 5:1 | 11.76% | 26 | 18 | 59 | 59.1% | 30.6% | 149 | 220 |
| 10:1 | 7.84% | 33 | 11 | 106 | 75.0% | 23.7% | 216 | 440 |
| 20:1 | 7.84% | 33 | 11 | 106 | 75.0% | 23.7% | 326 | 880 |
| 50:1 | 1.96% | 43 | 1 | 475 | 97.7% | 8.3% | 525 | 2200 |

![Bankruptcy recall and false-positive rate by assumed error cost](bankruptcy_decisions.svg)

**Primary 20:1 scenario:** threshold 4/51 = 7.84%, recall 75%, precision 23.7%, specificity 92.0%, balanced accuracy 83.5%, and 139 of 1,364 observations flagged (10.2%). The fixed 0.5 rule flags none. The selected rule costs 326 illustrative units versus 880 for flag-none/default and 1,320 for flag-all, a 63.0% reduction versus the default. These are hypothetical normalized error costs, not measured financial savings.

The original holdout has already been examined, making this a retrospective extension rather than fresh independent confirmation. The training out-of-fold scores are used for selection and not unbiased validation; actual exposures, review costs, calibration and external or temporal validation are needed before real decisions. The complete confusion counts and all baselines are recorded in [metrics.json](metrics.json).

## 2. Property valuation — expanding-window validation

414 historical transactions, 5 property/location predictors. The model trains on 286 observations in the first nine distinct transaction-month groups and retains all 128 observations in the final three groups for out-of-time evaluation. Four earlier expanding-window folds select the regularization strength by RMSE. Value units are 10,000 NTD per ping, not USD.

| Metric | Training-mean baseline | NumPy ridge | scikit-learn ridge |
|---|---:|---:|---:|
| R² | -0.004 | 0.621 | 0.621 |
| RMSE | 13.240 | 8.139 | 8.139 |
| MAE | 10.856 | 5.588 | 5.588 |

RMSE is 38.5% lower than the training-mean baseline. The fixed-model holdout-row bootstrap 95% percentile interval is [6.20, 9.80] in the original target units (250 resamples). The maximum absolute prediction difference from matching Ridge is 1.94e-07 target units. Residual dispersion and larger errors on high-value observations show that location and size proxies do not capture all pricing effects.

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
| Ridge | 74 | 3.87e-08 | Gradient tolerance |
| Logistic | 335 | 9.69e-09 | Gradient tolerance |

All reported candidate folds converged. The plot uses the objective value minus the final accepted objective on a logarithmic scale (floored at 1e-15); it is a convergence diagnostic, not a statistical error bound.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python datasets.py
python benchmark.py --report out/results.json --plots --plot-dir out
```

The checked-in [metrics.json](metrics.json) contains full CV fold scores, all holdout metrics, bankruptcy curve coordinates, optimizer diagnostics and source file hashes.

Recorded runner environment: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0; numerical-library thread count 1. Timings vary by machine.

## Limitations

- The evaluation uses one held-out partition per dataset; descriptive bootstrap intervals do not account for model training, hyperparameter selection or geographic/time dependence.
- The bankruptcy study is retrospective, has no firm/date identifiers for grouped or chronological testing, and detects no bankruptcies at the default threshold. The alternative training-selected threshold improves retrospective recall, but has false alarms and relies on assumed costs.
- The credit study uses historical observations from a single population/time period; no modern or out-of-time credit validation, fairness/deployment review, economic cost matrix or external calibration study is claimed.
- The property data cover one locality, a small historical sample and limited explanatory factors.
- Matched-reference parity is not evidence that custom code is generally faster, better or more production-ready than scikit-learn.
- Archived examples are separate from the financial evaluations. No official competition scores or professional investment outcomes are claimed.
