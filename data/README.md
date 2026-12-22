# Data — Telco Customer Churn

`telco_churn.csv` (7,043 customers) is the IBM sample **Telco Customer Churn**
dataset, widely mirrored (originally
[IBM / Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)).
It is small (~1 MB) and committed here so everything runs out of the box.

One row per customer, with:
- **Demographics:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- **Account:** `tenure` (months), `Contract`, `PaperlessBilling`, `PaymentMethod`,
  `MonthlyCharges`, `TotalCharges`
- **Services:** `PhoneService`, `MultipleLines`, `InternetService`,
  `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`,
  `StreamingTV`, `StreamingMovies`
- **Target:** `Churn` (Yes/No → 1/0)

**Known data issue:** `TotalCharges` has 11 blank values, all for tenure-0
customers who haven't been billed. `load_data()` coerces the column to numeric
and fills those with 0.
