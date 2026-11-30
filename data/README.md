# Data

This project uses the **IBM Telco Customer Churn** dataset (also distributed as
"Telco customer churn" on Kaggle). It is a public, de-identified sample of a
fictional telecommunications company with 7,043 customers and 21 columns.

Raw data is **not committed** to this repository. The loader expects:

```
data/raw/telco_churn.csv
```

## Download

- Kaggle: <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
- IBM GitHub mirror (used for this build):
  <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv>

PowerShell:

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest `
  -Uri "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" `
  -OutFile "data/raw/telco_churn.csv"
```

Bash:

```bash
mkdir -p data/raw
curl -L \
  "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" \
  -o data/raw/telco_churn.csv
```

## Verified file

| Property | Value |
| --- | --- |
| Rows | 7,043 |
| Columns | 21 |
| Churn rate | 26.54% (1,869 Yes / 5,174 No) |
| Blank `TotalCharges` values | 11 |
| SHA-256 | `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91` |

The CSV is read-only from the project's perspective: cleaning happens in memory
(`src/data.py`), and the raw file is never modified.

## Schema

| Column | Type | Notes |
| --- | --- | --- |
| `customerID` | string | Identifier, dropped before modeling |
| `gender` | categorical | Female / Male |
| `SeniorCitizen` | integer | 0 / 1 |
| `Partner`, `Dependents` | categorical | Yes / No |
| `tenure` | integer | Months with the company |
| `PhoneService`, `MultipleLines` | categorical | |
| `InternetService` | categorical | DSL / Fiber optic / No |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport` | categorical | |
| `StreamingTV`, `StreamingMovies` | categorical | |
| `Contract` | categorical | Month-to-month / One year / Two year |
| `PaperlessBilling` | categorical | Yes / No |
| `PaymentMethod` | categorical | |
| `MonthlyCharges` | float | USD |
| `TotalCharges` | string in raw file | Converted to numeric; 11 blanks become NaN and are median-imputed inside the training pipeline |
| `Churn` | target | Yes / No, encoded as 1 / 0 |

## License

The dataset is provided by IBM for educational and research use. Refer to the
Kaggle and IBM links above for the applicable terms. This repository's MIT
license covers the code, not the data.
