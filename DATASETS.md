# Dataset sources and provenance

The source datasets remain with their original publishers; raw credit records and property data are not redistributed in this repository. The downloader checks pinned SHA-256 hashes of all original UCI source files. The 30 December 2026 GitHub Actions experiment downloaded the files from official UCI links.

| Experiment | Source | Records | Features used | Evaluation |
|---|---|---:|---:|---|
| KNN | [UCI Taiwanese Bankruptcy Prediction](https://doi.org/10.24432/C5004D) | 6,819 | 95 financial indicators | Stratified 80/20; 5-fold training CV by average precision |
| Ridge | [UCI Real Estate Valuation](https://doi.org/10.24432/C5J30W) | 414 | 5 property/location features | Final 3 transaction-month groups; expanding-window training CV |
| Logistic | [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) | 30,000 | 19 account/payment history variables | Stratified 80/20; 5-fold training CV |

## Public finance data

**Taiwanese Bankruptcy Prediction** (2020). UCI Machine Learning Repository. DOI [10.24432/C5004D](https://doi.org/10.24432/C5004D). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Historical Taiwan Economic Journal data from 1999–2009, containing financial indicators for profitability, liquidity, leverage and other accounting characteristics. The binary target is `Bankrupt?` (220 positive labels); no identifiers or dates are supplied for temporal/grouped evaluation. The original CSV is downloaded from UCI, schema and target counts are checked, and its SHA-256 is recorded in each full report. Its observed digest from the [recorded full-data run](https://github.com/DimitriAntypas/ModelCore/actions/runs/52756310657) is now pinned in the downloader.

**Real Estate Valuation** — Yeh, I. (2018). UCI Machine Learning Repository. DOI [10.24432/C5J30W](https://doi.org/10.24432/C5J30W). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset records historical property transactions in New Taipei City, Taiwan. Its target is house price per unit area, in units of 10,000 New Taiwan dollars per ping (approximately 3.3 square meters). We exclude the row identifier, use transaction date exclusively to define ordered cohorts, and replace MRT distance with a fixed log(1 + distance) transform.

**Default of Credit Card Clients** — Yeh, I. (2009). UCI Machine Learning Repository. DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Historical Taiwanese credit-card records include credit limit, repayment status, statement balances and payment history for April–September 2005, with the subsequent default label. We retain only the 19 account and transaction-history predictors; exclude ID, sex, education, marital status and age. Excluding those fields does not establish fairness or remove proxy effects. No personal account-level predictions are published.

```bash
python datasets.py
```

The script downloads each archive from UCI, extracts the specified file and stores it in the ignored local `data/` directory. All three source files are checked against pinned SHA-256 values; the bankruptcy CSV is also schema-validated and its actual digest is recorded by the benchmark. Users with the spreadsheet already downloaded can place it there manually. A changed source hash causes a clear failure instead of silently evaluating different data.

| Source file | Recorded SHA-256 |
|---|---|
| data.csv (bankruptcy) | `67bf2e7c75490f7ad3f76bbce57d49cdc25967cdab607527b94f944863fa14d8` |
| default of credit card clients.xls | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |
| Real estate valuation data set.xlsx | `597d72fcc6c0539e6035a033ddb387db48fff3fb1f3c98fee31fe081c64a9059` |

## Original notebooks

The [archive](archive/) preserves the original academic notebooks and their historical outputs, including the introductory Ames Housing and UCI Heart Disease exercises. Those original results are not the portfolio evaluation. The three financial datasets were deliberately selected to demonstrate quantitative-finance applications with reproducible validation, without suggesting health or lending decisions.
