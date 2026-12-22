# Telco Customer Churn — who to call, and is it worth it?

> Predict which subscribers will cancel, then decide who the retention team
> should call given a limited budget.
>
> **Result:** ROC-AUC **0.843** on a held-out test set. Calling the **top 20%**
> riskiest customers reaches **50.5% of all churners** (2.53× better than random),
> and a cost-benefit on offer-cost vs customer lifetime value projects a
> **net ~₦934k saved per 1,000 customers** targeted.

![permutation importance](images/permutation_importance.png)

## Problem
Keeping a subscriber is far cheaper than winning a new one, but the retention
team can only phone so many people a week. Two questions: (1) *who* is about to
churn, and (2) given a fixed budget, is calling them actually worth the offer we
have to make? A ranked risk score plus a cost model answers both.

## Data
IBM's [Telco Customer Churn](data/README.md): **7,043 customers**, 19 features
(contract, tenure, services, charges, payment method) and a churn flag. Overall
churn rate **26.5%**. See [data/README.md](data/README.md).

## Approach
1. **EDA** — churn rate by contract, tenure band and payment method.
2. **Pipeline + ColumnTransformer** — median-impute + scale the numerics,
   one-hot the categoricals (`handle_unknown="ignore"`), all inside the pipeline
   so nothing leaks across the train/test boundary.
3. **Model battle** — LogisticRegression vs RandomForest vs XGBoost, compared
   with 5-fold stratified cross-validation on ROC-AUC.
4. **Explain** — permutation importance (unbiased) + SHAP for individual
   customers.
5. **Business output** — lift/targeting analysis and a ₦ cost-benefit on
   offer cost vs customer lifetime value (CLV).

## Results

**EDA — churn is concentrated, not random:**

| cut | highest-churn group | rate |
|---|---|---:|
| Contract | Month-to-month | **42.7%** (vs 2.8% two-year) |
| Payment | Electronic check | **45.3%** |
| Tenure | 0–12 months | highest; falls steadily with tenure |

**Model battle (5-fold CV ROC-AUC):**

| model | CV AUC |
|---|---:|
| RandomForest | **0.847** |
| LogisticRegression | 0.846 |
| XGBoost | 0.841 |

The three are within noise of each other (~0.84) — on this dataset the fancy
models don't beat logistic regression, so RandomForest won by a hair. Test
ROC-AUC of the winner: **0.843** (no overfitting vs CV).

**What drives churn** (permutation importance, confirmed by SHAP):
`Contract` dominates, then `tenure`, `InternetService` (fiber) and
`TotalCharges` — i.e. **month-to-month customers early in their tenure on fiber
are the high-risk core.** See [images/shap_summary.png](images/shap_summary.png).

**Business output:**
- **Targeting:** the top 20% of risk scores contains **50.5%** of all churners
  (189 of 374 in the test set) — a **2.53× lift** over calling at random.
- **Cost-benefit** (CLV ₦48,000 per saved customer over 24 months, ₦5,000 offer,
  30% of true churners actually saved): targeting the top 20% nets
  **₦1.32M on the test set, ≈ ₦934k per 1,000 customers** after offer spend.

> Assumptions (margin, horizon, offer cost, success rate) are declared at the
> top of [`src/train.py`](src/train.py) — change them and the ₦ figures update.

## Run it
```bash
pip install -r requirements.txt
python -m src.train       # EDA + model battle + SHAP + business analysis, saves plots
pytest -q                 # schema tests + ROC-AUC >= 0.80 quality gate
```
Or with Docker:
```bash
docker build -t telco-churn . && docker run --rm telco-churn
```

## Interview notes (STAR)
- **S:** The retention team found out about cancellations too late and had no way
  to prioritise a limited call budget.
- **T:** Rank customers by churn risk and show whether acting on that ranking
  pays for itself.
- **A:** Built a leakage-safe scikit-learn Pipeline (ColumnTransformer for
  scaling + one-hot), compared three model families with 5-fold CV, explained the
  winner with permutation importance and SHAP, then converted scores into a
  lift/targeting view and a CLV-based cost-benefit.
- **R:** ROC-AUC 0.843; top-20% targeting captures ~50% of churners at 2.53× lift,
  for a projected ~₦934k net saving per 1,000 customers.

**Follow-ups I can answer:**
- *Why ROC-AUC, not accuracy?* Churn is imbalanced (26.5%); accuracy rewards
  always predicting "stay". AUC measures ranking quality, which is what a
  prioritised call list needs.
- *Why permutation importance over the built-in kind?* Tree built-in importance
  is biased toward high-cardinality features; permutation importance measures the
  real drop in test AUC when a feature is shuffled.
- *Which model, and why?* All three tie ~0.84 — so I'd ship logistic regression
  for its speed and transparency, and keep RandomForest/SHAP for explanation.
- *How would I set the call list each week?* Score everyone, sort by risk, take as
  many from the top as the budget allows — the cost-benefit sets where to stop.

## Limitations & next steps
- **Point-in-time snapshot** — no behavioural trend (usage trajectory, recent
  support tickets) which usually lifts churn models further.
- **Assumed economics** — CLV and offer-success are estimates; the model's
  *ranking* is data-driven, the ₦ figures are a planning tool, not a guarantee.
- **Uncalibrated probabilities** — fine for ranking; add `CalibratedClassifierCV`
  before using the scores as literal churn probabilities.
