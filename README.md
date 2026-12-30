# ModelCore — Quantitative Machine Learning from First Principles

[![CI](https://github.com/DimitriAntypas/ModelCore/actions/workflows/ci.yml/badge.svg)](https://github.com/DimitriAntypas/ModelCore/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)](requirements.txt)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DimitriAntypas/ModelCore/blob/main/ModelCore.ipynb)

A transparent quantitative modeling toolkit implementing **K-nearest neighbors, multivariate ridge regression, and binary logistic regression from first principles in NumPy**. The project demonstrates mathematical optimization, rigorous train/validation/test separation, statistical evaluation, reproducibility, and financial applications using public historical datasets.

**Original developer: Dimitri Antypas.** ModelCore extends three original academic machine-learning notebooks into a unified research portfolio. Unlike an AutoML framework, the emphasis is on understanding and verifying the estimators themselves: objective functions, analytic derivatives, regularization, convergence and independent numerical parity with scikit-learn.

| 3 algorithms implemented directly | 37,233 records across source datasets | 18 previously passing numerical tests | 6,000 held-out credit records |
| :--- | :--- | :--- | :--- |
| KNN, ridge, logistic | Corporate bankruptcy + property valuation + credit default | Finite differences, model parity, data integrity | Probability-focused default evaluation |

## Finance applications & results

| Experiment | Holdout design | Custom model result | Baseline/reference |
|---|---|---:|---:|
| **Credit default** (30,000 records) | Stratified 6,000-record holdout | **0.704 ROC-AUC**, 0.489 average precision | 0.500 AUC for training prior; 0.704 matched scikit-learn |
| **Property valuation** (414 transactions) | Final 3 transaction-month groups, 128 records | **0.621 R²**, 8.14 RMSE | 13.24 RMSE for training mean |
| **Corporate bankruptcy** (6,819 records) | Stratified 20% holdout | Pending verified full-data run | Training prevalence and matched KNN |

![Credit default and property valuation holdout evaluation](finance_evaluation.png)

The property model reduced RMSE by **38.5%** against the training-mean baseline, in the original dataset's target units (10,000 New Taiwan dollars per ping). The credit model achieved ROC-AUC **0.704**, average precision **0.489** and Brier score **0.148** (versus 0.172 for the training-prior baseline). Its recall at the illustrative 0.5 threshold was only 21.3%, so the probability metrics and calibration matter more than raw accuracy.

The corporate bankruptcy experiment uses historical Taiwanese financial indicators (1999–2009), not consumer payment records. Its results are pending full-data verification. The two previously recorded regression results come from historical public research data, not simulated or live investment performance. They demonstrate statistical modeling, risk estimation and validation; they are **not** a production lending or valuation tool.

## Methodology

```mermaid
flowchart LR
 A["Raw dataset"] --> B["Fixed external holdout"]
 B --> C["Training folds"]
 C --> D["Fit scaler within each fold"]
 D --> E["Select k or L2 via CV"]
 E --> F["Refit NumPy estimator"]
 B --> G["Evaluate only after selection"]
 F --> G
 G --> H["Matched scikit-learn and dummy baseline"]
 G --> I["Metrics, residuals, calibration"]
```

- **KNN:** batched squared Euclidean distances, neighbor-vote bankruptcy risk scores, deterministic tie handling and 5-fold selection of k by average precision.
- **Ridge regression:** multivariate squared-loss optimization with L2 regularization, an unpenalized intercept and chronological validation grouped by transaction month.
- **Logistic regression:** numerically stable sigmoid and binary negative log-likelihood, L2 regularization, stratified cross-validation and probability metrics (ROC-AUC, average precision, Brier score, log loss and calibration).
- **Optimization:** NumPy batch gradient descent with Armijo backtracking, analytic gradients, objective history, gradient-norm stopping and finite-difference verification.
- **Leakage-aware evaluation:** training-only median imputation and standardization in each fold; independent holdout label access only for final evaluation.

![Regularized gradient descent convergence and probability calibration](optimization_diagnostics.png)

The matched ridge and logistic reference predictions differ from the direct NumPy models by less than 4 × 10⁻⁷ in their respective prediction/probability units. This is implementation validation, not a claim of superior predictive performance.

The checked-in regression metrics and plots are from the prior verified run; rerun the benchmark for the complete three-study report and bankruptcy curves.

See [mathematical derivations](METHODOLOGY.md), [the complete evaluation](RESULTS.md), [data sources and hashes](DATASETS.md) and [machine-readable metrics](metrics.json).

## Run and reproduce

Python 3.12, one numerical-library thread, pinned dependencies:

```bash
git clone https://github.com/DimitriAntypas/ModelCore.git
cd ModelCore
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -v
```

**Full real-data evaluation:**

```bash
python datasets.py
python benchmark.py --report out/results.json --plots --plot-dir out
```

The downloader retrieves original public data from UCI; existing spreadsheet digests are pinned, and the bankruptcy CSV digest is recorded with the run pending independent pinning. Raw datasets are not rehosted here. An offline synthetic smoke experiment also exercises the workflow:

```bash
python benchmark.py --smoke --report out/smoke.json
```

Open the [interactive notebook](ModelCore.ipynb) for the derivations, examples and end-to-end benchmark, or use the [Colab link](https://colab.research.google.com/github/DimitriAntypas/ModelCore/blob/main/ModelCore.ipynb).

## Repository map

| File | Purpose |
|---|---|
| `models.py` | Three NumPy estimators, standardization, stable loss functions and gradient descent |
| `datasets.py` | Verified source downloads and deterministic feature preparation |
| `benchmark.py` | Cross-validation, holdout evaluation, reference parity, bootstrap diagnostics and figures |
| `test_models.py` | 18 mathematical correctness and validation tests |
| `ModelCore.ipynb` | Interactive, combined quantitative-modeling tutorial |
| `METHODOLOGY.md`, `RESULTS.md`, `DATASETS.md` | Mathematical derivations, complete results and source attribution |
| `archive/` | Two original regression notebooks (author heading updated) |
| `.github/workflows/ci.yml` | Automated numerical tests and offline benchmark; optional full evaluation on demand |

## Original project and portfolio extension

**Original academic project developer: Dimitri Antypas.** The two retained regression notebooks retain their historical code, outputs and course context in [archive/](archive/), including their references to instructor-provided gradient-descent foundations.

ModelCore is maintained by Dimitri Antypas. The AI-assisted portfolio extension adds multivariate regularization, optimized training, numerical reference validation, finance datasets and reproducible evaluation. The original course notebook results and new portfolio experiments are intentionally kept separate.

The historical credit-card and corporate bankruptcy data, small real-estate sample and fixed holdout splits limit external validity. Bankruptcy records lack firm identifiers and dates for grouped or chronological validation; the study is retrospective classification, not a validated forecasting horizon. The project is educational; no production-risk, fair-lending, current-market or investment-performance claim is made. Dataset licensing and attribution are documented in [DATASETS.md](DATASETS.md).
