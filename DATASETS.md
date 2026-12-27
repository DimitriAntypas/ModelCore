# Dataset sources and provenance

The source datasets remain with their original publishers; raw credit records and property data are not redistributed in this repository. The downloader checks the SHA-256 hashes of the original UCI spreadsheets. The local experiment used the verified files from the official UCI download links.

| Experiment | Source | Records | Features used | Evaluation |
|---|---|---:|---:|---|
| KNN | [Iris, scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) | 150 | 4 measurements | Stratified 80/20; 5-fold training CV |
| Ridge | [UCI Real Estate Valuation](https://doi.org/10.24432/C5J30W) | 414 | 5 property/location features | Final 3 transaction-month groups; expanding-window training CV |
| Logistic | [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) | 30,000 | 19 account/payment history variables | Stratified 80/20; 5-fold training CV |

## Public finance data

**Real Estate Valuation** — Yeh, I. (2018). UCI Machine Learning Repository. DOI [10.24432/C5J30W](https://doi.org/10.24432/C5J30W). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset records historical property transactions in New Taipei City, Taiwan. Its target is house price per unit area, in units of 10,000 New Taiwan dollars per ping (approximately 3.3 square meters). We exclude the row identifier, use transaction date exclusively to define ordered cohorts, and replace MRT distance with a fixed log(1 + distance) transform.

**Default of Credit Card Clients** — Yeh, I. (2009). UCI Machine Learning Repository. DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Historical Taiwanese credit-card records include credit limit, repayment status, statement balances and payment history for April–September 2005, with the subsequent default label. We retain only the 19 account and transaction-history predictors; exclude ID, sex, education, marital status and age. Excluding those fields does not establish fairness or remove proxy effects. No personal account-level predictions are published.

```bash
python datasets.py
```

The script downloads each archive from the official dataset page, extracts only the specified spreadsheet, validates its SHA-256 and stores it in the ignored local `data/` directory. Users with the spreadsheet already downloaded can place it there manually. A changed source hash causes a clear failure instead of silently evaluating different data.

| Spreadsheet | Verified SHA-256 |
|---|---|
| default of credit card clients.xls | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |
| Real estate valuation data set.xlsx | `597d72fcc6c0539e6035a033ddb387db48fff3fb1f3c98fee31fe081c64a9059` |

## Original notebooks

The [archive](archive/) preserves the original academic notebooks and their historical outputs, including the introductory Ames Housing and UCI Heart Disease exercises. Those original results are not the portfolio evaluation. The new property and default datasets were deliberately selected to demonstrate quantitative-finance applications with reproducible validation, without suggesting health or lending decisions.
