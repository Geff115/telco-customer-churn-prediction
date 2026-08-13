# Customer Churn Prediction: Problem Framing and Data Understanding

Machine learning analysis of customer churn for a telecommunications provider, covering business problem framing, data quality investigation, exploratory analysis, and a modelling proposal.

Completed as Week 1 of the [AnalystLab Africa](https://www.linkedin.com/company/analystlab-africa/) Machine Learning Internship Programme.

---

## Overview

A telecoms provider loses revenue to customers who cancel their subscriptions, and by the time a cancellation is processed it is too late to intervene. This project establishes whether churn can be predicted from customer account data early enough to act on, what the data can and cannot support, and how such a model should be built and evaluated.

This phase deliberately produces no trained model. The output is a rigorous understanding of the problem and the data, which is what determines whether the modelling that follows is worth anything.

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM Sample Data Sets), 7,043 customers and 21 features.

---

## Key Findings

### Contract type is the strongest single predictor

| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,875 | **42.7%** |
| One year | 1,472 | 11.3% |
| Two year | 1,685 | **2.9%** |

A fifteen-fold difference between the extremes. The highest-risk group is also the largest, at 55% of the customer base.

### Churn risk decays monotonically with tenure

Churn falls from 53.3% in a customer's first six months to 6.6% beyond five years, with no reversal at any point. 1,470 customers currently sit in that first six-month window, making it the largest single pocket of risk in the base.

### The two strongest features interact

| Contract | DSL | Fiber optic | No internet |
|---|---|---|---|
| Month-to-month | 32.2% | **54.6%** | 18.9% |
| One year | 9.3% | 19.3% | 2.5% |
| Two year | 1.9% | 7.2% | **0.8%** |

Fiber optic raises churn by 22 percentage points on month-to-month contracts but only 5 points on two year contracts. The effect is conditional rather than constant, which is a direct argument for tree-based models over plain logistic regression.

### Payment method separates sharply

Electronic check users churn at 45.3%, roughly three times the rate of customers on automatic payment methods (credit card 15.3%, bank transfer 16.7%). Likely a proxy for commitment rather than a cause.

### Eleven missing values that standard checks do not detect

`df.isnull().sum()` reports zero missing values across all 21 columns. That result is wrong. Eleven rows hold a single space character in `TotalCharges`, which passes the null check while carrying no information.

All eleven belong to customers with `tenure == 0`, meaning they had not completed a billing cycle. Median imputation, the reflexive fix, would have assigned roughly $1,397 of billing history to customers who had been billed nothing at all.

The rows were dropped rather than filled, for a reason that concerns the label rather than the feature: all eleven carry `Churn = No`, and that value is structurally determined rather than observed. A customer who has not reached their first bill cannot have churned yet. Retaining them would teach a model that `tenure == 0` implies retention, which is an artifact of the snapshot date.

### Gender carries no signal

27.0% churn for female customers against 26.2% for male, on groups of roughly 3,500 each. Recommended for exclusion on both statistical and fairness grounds: a demographic attribute with no predictive value should not influence which customers receive retention offers.

---

## Why Accuracy Is the Wrong Metric

The dataset is imbalanced at 73.4% retained against 26.6% churned.

A model that predicts "will not churn" for every customer, identifies zero churners and delivers no business value would score **73.4% accuracy**.

The metric strategy proposed instead:

| Metric | Role | Rationale |
|---|---|---|
| **Recall** | Primary | Missing a churner costs roughly 10x more than a wasted retention offer |
| **Precision** | Constraint | Prevents the degenerate flag-everyone solution |
| **F2 score** | Balanced | F1 weights precision and recall equally, which contradicts a 10:1 cost ratio |
| **PR-AUC** | Model selection | ROC-AUC can score well by identifying the retained majority, the same weakness accuracy has |
| Accuracy | Excluded | Achievable by a model that does nothing |

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── customer-churn-prediction-data-inspection.ipynb
└── reports/
    ├── Business_Understanding_Report.pdf
    ├── Dataset_Inspection_Report.pdf
    └── Machine_Learning_Proposal.pdf
```

### Reports

| Document | Contents |
|---|---|
| **Business Understanding Report** | Business context, churn economics, cost asymmetry between error types, success criteria |
| **Dataset Inspection Report** | Data quality findings, diagnosis and cleaning decisions with alternatives considered |
| **Machine Learning Proposal** | Problem formulation, metric strategy, algorithm recommendations, preprocessing pipeline |

### Notebook

Covers dataset inspection, problem framing and exploratory analysis in a single reproducible document. Runs end to end from a clean kernel, with eight figures.

---

## Running It

```bash
git clone https://github.com/<your-username>/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook notebooks/customer-churn-prediction-data-inspection.ipynb
```

The notebook resolves the dataset path automatically, checking a Kaggle input directory before falling back to the local `data/` folder, so it runs unmodified in either environment.

---

## Data Quality Summary

| # | Finding | Severity | Action |
|---|---|---|---|
| 1 | `TotalCharges` stored as string rather than numeric | High | Converted with `pd.to_numeric(errors='coerce')` |
| 2 | 11 blank values invisible to `.isnull()`, all at `tenure == 0` | High | Rows dropped; target label uninformative by construction |
| 3 | 7 columns encode "no service" as a separate third category | Medium | Collapsed to `No` |
| 4 | `SeniorCitizen` is int 0/1 while other binaries use Yes/No | Low | Treated as categorical, excluded from numeric operations |
| 5 | `TotalCharges` correlates 0.9996 with `tenure` × `MonthlyCharges` | Medium | Modelling consideration; affects linear models only |
| 6 | Target imbalanced at 73.4 / 26.6 | High | Accuracy excluded; splits stratified |
| 7 | `customerID` unique to every row | Low | Dropped before modelling |

No true duplicate rows exist. The 22 rows that are identical once `customerID` is removed are legitimately different customers sharing a profile, not data errors.

Final cleaned dataset: **7,032 rows**, churn rate **26.58%**.

---

## Tech Stack

Python 3, pandas, NumPy, Matplotlib, seaborn, Jupyter.

---

## Next Phase

Model development: baseline logistic regression, Random Forest and gradient boosting, hyperparameter tuning via stratified cross-validation, decision threshold optimisation against the precision-recall curve, and feature importance analysis.

---

## Author

**Gabriel Effangha**
Machine Learning Intern, AnalystLab Africa
Data Science student, IU International University of Applied Sciences

---

## Acknowledgements

Dataset published by IBM as part of its Sample Data Sets and distributed via Kaggle. Programme structure and assignment brief by AnalystLab Africa.
