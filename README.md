# Customer Churn Prediction: Data Understanding and Preprocessing Pipeline

End-to-end analysis and preprocessing of telecommunications customer churn data, covering business problem framing, data quality investigation, exploratory analysis, feature engineering, and the production of a machine-learning-ready dataset.

Weeks 1 and 2 of the [AnalystLab Africa](https://www.linkedin.com/company/analystlab-africa/) Machine Learning Internship Programme.

---

## Overview

A telecoms provider loses revenue to customers who cancel their subscriptions, and by the time a cancellation is processed it is too late to intervene. This project establishes whether churn can be predicted early enough to act on, what the data can and cannot support, and builds the preprocessing pipeline that model development will run on.

No model is trained yet, by design. The output is a rigorous understanding of the problem, a documented set of preprocessing decisions, and a clean dataset. Getting this stage wrong makes everything downstream a well-optimised mistake.

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM Sample Data Sets), 7,043 customers and 21 features.

**Final output:** 7,032 rows, 28 features, no nulls, all numeric, stratified train and test splits with and without scaling.

---

## Key Findings

### An engineered feature outperformed every raw one

Exploratory analysis showed that contract type and internet service **interact** rather than acting independently. Encoding that interaction as a single flag produced the strongest predictor in the dataset:

| Segment | Customers | Churn rate |
|---|---|---|
| Month-to-month + fiber optic + electronic check | 1,307 | **60.4%** |
| Rest of customer base | 5,725 | 18.9% |

Correlation with churn of **0.365**, exceeding `tenure` at -0.354. The segment is 18.6% of the base, so this is a retention target the business can act on immediately, with or without a deployed model.

### Contract type is the strongest raw predictor

| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,875 | **42.7%** |
| One year | 1,472 | 11.3% |
| Two year | 1,685 | **2.9%** |

A fifteen-fold spread. The highest-risk group is also the largest, at 55% of customers.

### The interaction, in full

| Contract | DSL | Fiber optic | No internet |
|---|---|---|---|
| Month-to-month | 32.2% | **54.6%** | 18.9% |
| One year | 9.3% | 19.3% | 2.5% |
| Two year | 1.9% | 7.2% | **0.8%** |

Fiber optic raises churn by 22 percentage points on month-to-month contracts but only 5 points on two year contracts. The effect is conditional, not constant, which is a direct argument for tree-based models over plain logistic regression.

### Churn risk decays sharply with tenure

53.3% in a customer's first six months, falling monotonically to 6.6% beyond five years. 1,470 customers sit in that first six-month window, making new-customer onboarding the largest single pocket of risk.

### Eleven missing values that standard checks do not detect

`df.isnull().sum()` reported zero missing values across all 21 columns. That result is wrong. Eleven rows hold a single space character in `TotalCharges`, which passes a null check while carrying no information. The clue was the column's dtype, not its null count.

All eleven belong to customers with `tenure == 0`. Median imputation, the reflexive fix, would have assigned roughly $1,397 of billing history to customers who had been billed nothing.

They were dropped for a reason concerning the label rather than the feature: all eleven carry `Churn = No`, and that value is structurally determined rather than observed. A customer who has not reached their first bill cannot have churned yet. Retaining them would teach a model that `tenure == 0` implies retention, which is an artifact of the snapshot date.

---

## Why Accuracy Is the Wrong Metric

The cleaned dataset is imbalanced at 73.4% retained against 26.6% churned.

A model that predicts "will not churn" for every customer, identifies zero churners and delivers no business value would score **73.4% accuracy**.

| Metric | Role | Rationale |
|---|---|---|
| **Recall** | Primary | Missing a churner costs roughly 10x more than a wasted retention offer |
| **Precision** | Constraint | Prevents the degenerate flag-everyone solution |
| **F2 score** | Balanced | F1 weights precision and recall equally, contradicting a 10:1 cost ratio |
| **PR-AUC** | Model selection | ROC-AUC can score well by identifying the retained majority, the same weakness accuracy has |
| Accuracy | Excluded | Achievable by a model that does nothing |

---

## Preprocessing Pipeline

Ten steps, of which **three correctly did nothing**.

| Step | Action | Rationale |
|---|---|---|
| Missing values | 11 rows dropped | Found via dtype inspection, not `.isnull()`. Target label structurally determined |
| Duplicates | **None removed** | Zero true duplicates. The 22 profile matches are different customers sharing a profile |
| Data types | `TotalCharges` string to float | Coercion exposed the disguised blanks |
| Inconsistent values | 7 columns collapsed to binary | `'No internet service'` fully determined by `InternetService` |
| Outliers | **None treated** | Zero detected by IQR or z-score. Features are structurally bounded |
| Feature engineering | 7 built, 5 retained | `HighRiskSegment` became the strongest predictor at 0.365 |
| Encoding | Binary, ordinal, one-hot by column semantics | Ordinal only where a genuine ordering exists |
| Scaling | StandardScaler on 3 features, fitted on train only | Split before scaling; test statistics confirm no leakage |
| Feature selection | **All 28 retained** | No removal criterion met; deferred to model-based selection |
| Export | 5 CSV files | Unscaled primary plus correctly built scaled splits |

### On the steps that did nothing

**No outliers exist in this dataset.** Zero by IQR fence, zero by |z| > 3, across all three numeric features. This is structural: `tenure` is capped at 72 months by how long the company has existed, and `MonthlyCharges` at 118.75 by the price of every service bundled. The IQR lower fence for `tenure` computes to -60 months, which no customer could occupy.

Forcing removals by tightening the fence would delete legitimate long-tenure, high-value customers, which are exactly the records the business most wants to understand.

**No features were dropped by filter.** Variance threshold removes nothing: the lowest variance is `PhoneService` at 0.0875, a 90/10 split rather than a constant column. Selection is better performed with model performance as the arbiter, once a model exists to measure against.

### Two engineered features were rejected

`AvgMonthlySpend` correlates 0.9962 with `MonthlyCharges`, making it a near-duplicate column.

`ChargeRatio` was designed to detect whether a customer's bill had recently risen, and returned a correlation of 0.012 with churn. It failed because `TotalCharges` is 0.9996 correlated with `tenure` × `MonthlyCharges`, so the ratio reduces to approximately 1 for nearly every customer. The dataset holds a single snapshot and no billing history, so the information the feature was meant to capture does not exist in the data.

Recording the rejection documents a real limitation of the dataset rather than a failure of technique.

### A near-zero correlation does not mean a useless feature

`NumServices` correlates -0.070 with churn. The relationship is non-monotonic: churn rises from 20.8% at zero services to 37.7% at two, then falls to 5.3% at seven. Pearson correlation averages the rising and falling halves against each other.

The feature was retained. A correlation-only filter would have discarded it.

### Feature importance methods disagree, and the disagreement is informative

| Rank | Random Forest | Mutual information |
|---|---|---|
| 1 | MonthlyCharges | **Contract** |
| 2 | TotalCharges | tenure |
| 3 | tenure | TenureGroup |

Mean decrease in impurity favours high-cardinality features: `MonthlyCharges` has over 1,500 distinct values and therefore many split points to accumulate small impurity reductions, while `Contract` has three. Mutual information does not share this bias, and its ranking matches the exploratory finding that contract type produces the widest churn separation of any single feature.

Using either method alone would give a distorted picture.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv     # raw source
│   └── processed/
│       ├── telco_churn_processed.csv            # primary deliverable, encoded, unscaled
│       ├── telco_churn_train.csv                # 5,625 rows, unscaled
│       ├── telco_churn_test.csv                 # 1,407 rows, unscaled
│       ├── telco_churn_train_scaled.csv         # StandardScaler fitted on train
│       └── telco_churn_test_scaled.csv          # transformed with train statistics
├── notebooks/
│   └── customer-churn-prediction-data-inspection.ipynb
└── reports/
    ├── Business_Understanding_Report.pdf
    ├── Dataset_Inspection_Report.pdf
    ├── Machine_Learning_Proposal.pdf
    └── Data_Preprocessing_Report.pdf
```

### Why five processed files

Saving a single scaled dataset would require fitting the scaler on all 7,032 rows before splitting, which leaks test-set statistics into training and produces an optimistic performance estimate.

The primary deliverable is therefore unscaled and encoded, so it can be split and scaled downstream without inheriting that problem. The scaled splits are provided alongside, built with the scaler fitted on training data only.

Verification: after transformation the training set shows mean 0.000 and standard deviation 1.000, while the test set shows approximately -0.03 and 0.98. That deviation is the evidence no leakage occurred. Exact zeros on both would indicate the scaler had seen the test set during fitting.

### Reports

| Document | Contents |
|---|---|
| **Business Understanding Report** | Business context, churn economics, cost asymmetry between error types, success criteria |
| **Dataset Inspection Report** | Data quality findings, diagnosis and cleaning decisions with alternatives considered |
| **Machine Learning Proposal** | Problem formulation, metric strategy, algorithm recommendations, preprocessing plan |
| **Data Preprocessing Report** | Outlier analysis, feature engineering evaluation, encoding and scaling decisions, feature selection |

### Notebook

Covers dataset inspection, problem framing, exploratory analysis, and the full preprocessing pipeline in a single reproducible document. Runs end to end from a clean kernel, with 13 figures.

---

## Running It

```bash
git clone https://github.com/Geff115/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook notebooks/customer-churn-prediction-data-inspection.ipynb
```

The notebook resolves the dataset path automatically, checking a Kaggle input directory before falling back to the local `data/` folder, so it runs unmodified in either environment.

---

## Final Dataset

| Property | Value |
|---|---|
| Rows | 7,032 |
| Features | 28 |
| Null values | 0 |
| Column types | All numeric |
| Target encoding | `Churn`: Yes = 1, No = 0 |
| Churn rate | 26.58%, identical in train and test |
| Split | 80/20 stratified, `random_state=42` |

Engineered features: `HighRiskSegment`, `NumServices`, `TenureGroup`, `AutoPay`, `HasProtection`.

Excluded: `customerID` (unique per row), `gender` (27.0% vs 26.2%, indistinguishable from noise, and a demographic attribute with no predictive value should not determine who receives a retention offer).

---

## Tech Stack

Python 3, pandas, NumPy, scikit-learn, SciPy, Matplotlib, seaborn, Jupyter.

---

## Next Phase

Model development: logistic regression baseline, Random Forest and gradient boosting, hyperparameter tuning via 5-fold stratified cross-validation, decision threshold optimisation against the precision-recall curve matched to retention team capacity, and feature importance analysis.

Evaluated on recall, F2 and PR-AUC. Accuracy reported for completeness but not used for any decision.

---

## Author

**Gabriel Effangha**
Machine Learning Intern, AnalystLab Africa
Data Science student, IU International University of Applied Sciences

---

## Acknowledgements

Dataset published by IBM as part of its Sample Data Sets and distributed via Kaggle. Programme structure and assignment briefs by AnalystLab Africa.
