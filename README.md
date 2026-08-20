# Customer Churn Prediction: End-to-End Machine Learning Project

A complete churn prediction project for a telecommunications provider, from business problem framing through data preparation and feature engineering to model selection, threshold tuning, and a deployment recommendation.

Weeks 1 to 3 of the [AnalystLab Africa](https://www.linkedin.com/company/analystlab-africa/) Machine Learning Internship Programme.

---

## Results

Seven classification algorithms compared on 7,032 telecom customers.

**Recommended model: Gradient Boosting.** At a realistic operating point it identifies **77% of customers who will churn**, reducing expected losses on a 1,407-customer test set from **$448,800 to $113,466**, a **74.7% reduction**.

| Model | Accuracy | Recall | F1 | F2 | ROC-AUC | PR-AUC | CV F2 |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting** | 0.7328 | **0.7995** | 0.6140 | **0.7133** | **0.8411** | **0.6535** | **0.7232** |
| Logistic Regression | 0.7313 | 0.7968 | 0.6119 | 0.7109 | 0.8341 | 0.6275 | 0.7222 |
| SVM (RBF) | **0.7811** | 0.6578 | 0.6150 | 0.6400 | 0.8180 | 0.5949 | 0.7134 |
| Decision Tree | 0.7278 | **0.7995** | 0.6096 | 0.7109 | 0.8244 | 0.6119 | 0.7089 |
| Random Forest | 0.7541 | 0.7727 | **0.6255** | 0.7063 | 0.8382 | 0.6441 | 0.7078 |
| Naive Bayes | 0.7534 | 0.6952 | 0.5998 | 0.6536 | 0.8214 | 0.5886 | 0.6681 |
| KNN (k=25) | 0.7797 | 0.5374 | 0.5646 | 0.5480 | 0.8228 | 0.6008 | 0.5486 |
| *Baseline (predict nobody churns)* | *0.7342* | *0.0000* | *0.0000* | *0.0000* | *0.5000* | *0.2658* | *0.0000* |

Model selection used cross-validated F2 on training folds only. The test set was evaluated once.

---

## The Central Finding

**The two models with the highest accuracy were the two worst at finding churners.**

Sorted by accuracy:

| Rank | Model | Accuracy | Churners found (of 374) |
|---|---|---|---|
| 1 | SVM | **78.1%** | 246 |
| 2 | KNN | 78.0% | **201** |
| 3 | Random Forest | 75.4% | 289 |
| 4 | Naive Bayes | 75.3% | 260 |
| 5 | **Predict nobody churns** | **73.4%** | **0** |
| 6 | **Gradient Boosting** | 73.3% | **299** |
| 7 | Logistic Regression | 73.1% | 298 |
| 8 | Decision Tree | 72.8% | 299 |

Three genuinely useful models score *below* a model that identifies nothing at all.

The mechanism is that accuracy counts true negatives, and on this dataset 73.4% of customers were always going to stay. A cautious model that flags few customers scores well precisely because it does little. Recall and precision both exclude true negatives, which is why they rank the models differently and more usefully.

**The cost of choosing on accuracy.** SVM misses 128 churners. Gradient Boosting misses 75. At roughly $1,200 in lost lifetime value per departed customer, that is **$63,600 on a test sample of 1,407**.

### The metric strategy used instead

| Metric | Role | Rationale |
|---|---|---|
| **Recall** | Primary | Missing a churner costs ~10x a wasted retention offer |
| **Precision** | Constraint | Prevents the degenerate flag-everyone solution |
| **F2** | Balanced | F1 weights precision and recall equally, contradicting a 10:1 cost ratio |
| **PR-AUC** | Model selection | ROC-AUC can score well on the retained majority, the same weakness accuracy has |
| Accuracy | Reported, not used | Achievable by a model that does nothing |

The difference is not cosmetic. **ROC-AUC spans 0.0231 across these models. PR-AUC spans 0.0649**, nearly three times wider, because it ignores the true negatives that compress the ROC ranking.

---

## Operating Points

The model outputs a probability. The business chooses how many customers to act on.

| Contacted | Churners found | Recall | Precision | Expected cost |
|---|---|---|---|---|
| None | 0 | 0% | — | **$448,800** |
| 140 (10%) | 104 | 27.8% | 74.3% | $325,512 |
| 281 (20%) | 181 | 48.4% | 64.4% | $235,800 |
| 422 (30%) | 250 | 66.8% | 59.2% | $156,024 |
| **562 (40%)** | **289** | **77.3%** | **51.4%** | **$113,466** |
| 703 (50%) | 321 | 85.8% | 45.7% | $79,644 |

Minimising cost alone drives the threshold to 0.085, flagging **1,080 of 1,407 customers**. That is arithmetically correct and operationally impossible, which is exactly why retention capacity is a binding business constraint rather than a formality.

---

## What Drives Churn

Permutation importance, measured as the drop in PR-AUC when each feature is shuffled:

| Feature | Importance | Business meaning |
|---|---|---|
| **Contract** | 0.1182 | Month-to-month 42.7% churn vs two-year 2.9% |
| **tenure** | 0.0885 | 53.3% in the first six months, 6.6% beyond five years |
| **Fiber optic** | 0.0418 | 41.9% vs 19.0% for DSL, at $91.50 vs $58.09/month |
| TotalCharges | 0.0377 | |
| HasProtection | 0.0132 | Tech support: 31.2% churn without, 15.2% with |

### The highest-risk segment

**Month-to-month + fiber optic + electronic check**

| Group | Customers | Churn rate |
|---|---|---|
| This segment | **1,307** | **60.4%** |
| Everyone else | 5,725 | 18.9% |

18.6% of the customer base, and more than half of it leaves. Actionable immediately with a database query, no model deployment required.

---

## A Finding That Revised an Earlier Claim

Week 2 reported the engineered `HighRiskSegment` feature as the strongest predictor in the dataset, at 0.365 correlation with churn, exceeding every raw feature.

Week 3 permutation importance ranks it **27th of 28**.

**Both measurements are correct.** The correlation described the feature *in isolation*. Permutation importance measures its contribution *inside a model that already contains other features*. Because `HighRiskSegment` is a deterministic function of `Contract`, `InternetService` and `PaymentMethod`, all still present, the model reconstructs the same information when the flag is shuffled.

The corrected claim:

- The **segment** is real and business-critical. 60.4% vs 18.9% still holds and is directly actionable.
- The **feature** earns its place for logistic regression, which cannot construct interactions on its own.
- The **feature** adds little for tree ensembles, which find the same interaction unaided.

MDI ranks it 7th while permutation ranks it 27th, and that gap is itself the diagnostic: MDI counts how often a feature was *used*, permutation measures whether the model would *suffer* without it. A redundant feature can be used often and needed never.

This is published rather than quietly dropped because a correction supported by evidence is more credible than consistency maintained by silence.

---

## Data Quality: Three Steps That Correctly Did Nothing

**Eleven missing values that standard checks cannot detect.** `df.isnull().sum()` reported zero across all 21 columns and was wrong. Eleven rows held a single space character in `TotalCharges`, which passes a null check while carrying no information. The clue was the column's dtype, not its null count.

All eleven belonged to customers with `tenure == 0`. Median imputation would have assigned ~$1,397 of billing history to customers who had been billed nothing. They were dropped for a reason concerning the **label**: all eleven carry `Churn = No`, structurally determined rather than observed, since a customer who has not reached their first bill cannot have churned yet.

**No outliers removed.** Zero detected by IQR fence or |z| > 3 across all three numeric features. This is structural: `tenure` caps at 72 months because that is how long the company has existed, `MonthlyCharges` at $118.75 because that is every service bundled. The IQR lower fence for `tenure` computes to -60 months, which no customer can occupy.

**No duplicates removed.** Zero true duplicates. The 22 rows identical once `customerID` is dropped are different customers legitimately sharing a profile.

**No features dropped by filter.** Variance threshold caught nothing; the lowest variance is `PhoneService` at 0.0875, a 90/10 split rather than a constant column.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv     # raw source
│   └── processed/
│       ├── telco_churn_processed.csv            # primary, encoded, unscaled
│       ├── telco_churn_train.csv                # 5,625 rows
│       ├── telco_churn_test.csv                 # 1,407 rows
│       ├── telco_churn_train_scaled.csv         # scaler fitted on train only
│       └── telco_churn_test_scaled.csv
├── notebooks/
│   └── customer-churn-prediction-data-inspection.ipynb
└── reports/
    ├── Business_Understanding_Report.pdf
    ├── Dataset_Inspection_Report.pdf
    ├── Machine_Learning_Proposal.pdf
    ├── Data_Preprocessing_Report.pdf
    ├── Business_Report.pdf
    ├── Model_Evaluation_Report.pdf
    ├── Feature_Importance_Report.pdf
    └── Data_Dictionary.pdf
```

### Reports

| Document | Audience | Contents |
|---|---|---|
| **Business Report** | Non-technical | Results, drivers, recommendations, and why accuracy is the wrong measure, argued in dollars |
| **Model Evaluation Report** | Technical | Full metric tables, class-weight ablation, threshold analysis, threats to validity |
| **Feature Importance Report** | Technical | MDI vs permutation, business interpretation, the Week 2 revision in full |
| **Data Dictionary** | Reference | Every column, its encoding, and why it exists |
| Business Understanding Report | Mixed | Churn economics and the cost asymmetry between error types |
| Dataset Inspection Report | Technical | Data quality findings and cleaning decisions with alternatives considered |
| Machine Learning Proposal | Technical | Problem formulation, metric strategy, algorithm plan |
| Data Preprocessing Report | Technical | Outlier analysis, feature engineering evaluation, encoding, selection |

### Notebook

Covers all three weeks in one reproducible document: inspection, framing, exploratory analysis, preprocessing, modelling and evaluation. Runs end to end from a clean kernel, with 23 figures.

---

## Methodology Notes

**Model selection never touched the test set.** All decisions used 5-fold stratified cross-validation on training data. An early version selected on test PR-AUC and was corrected, since choosing a model on its test score makes that score an optimistic fiction rather than an honest estimate.

**Split before scaling.** `StandardScaler` was fitted on training data only. The verification is that the test set comes out at mean -0.03 and standard deviation 0.98 rather than exactly 0 and 1. Exact values on both would indicate the scaler had seen the test set.

**No resampling.** At 2.76:1 the imbalance is moderate. An ablation showed `class_weight='balanced'` lifts recall from 0.5401 to 0.7968 while leaving PR-AUC essentially unchanged at 0.6289 vs 0.6275, meaning it moves the operating point rather than improving the ranking. Since threshold tuning does the same job transparently, SMOTE would add the risk of learning from synthetic customers without solving a remaining problem.

**A bug worth documenting.** `GradientBoostingClassifier` is the only estimator here without a `class_weight` parameter. A `sample_weight` passed at fit time is silently discarded by `clone()`, so cross-validation re-fits it unweighted. This made the model appear far worse than it was, an API difference masquerading as an algorithmic one. Fixed with a subclass applying the weighting inside `fit()`.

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

The notebook resolves the dataset path automatically, checking a Kaggle input directory before falling back to the local `data/` folder.

---

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), IBM Sample Data Sets. 7,043 customers, 21 features. After cleaning: **7,032 rows, 28 features, 26.58% churn**.

Engineered features: `HighRiskSegment`, `NumServices`, `TenureGroup`, `AutoPay`, `HasProtection`.

Excluded: `customerID` (unique per row), `gender` (27.0% vs 26.2% churn, indistinguishable from noise, and a demographic attribute with no predictive value should not determine who receives a retention offer).

---

## Tech Stack

Python 3, pandas, NumPy, scikit-learn, SciPy, Matplotlib, seaborn, Jupyter.

---

## Limitations

**No temporal dimension.** The dataset is a snapshot with no history of how charges or behaviour changed. The learning curve shows a training/validation gap of 0.0488 and a flat validation curve, indicating that more *customer records* would not improve the model. Different *kinds* of data would.

**Missing explanatory variables.** No support tickets, complaints, network quality or competitor pricing. The fiber optic finding is a direct casualty: the analysis shows fiber customers churning at 41.9% but cannot determine whether the cause is price or service quality.

**Single train/test split.** All test figures come from one 80/20 split. Repeated splits would give a more robust estimate.

**Untuned hyperparameters.** Models were configured with sensible defaults rather than grid-searched. The ranking could shift under tuning, particularly for SVM and Random Forest.

**The top two models are statistically indistinguishable.** Gradient Boosting leads Logistic Regression by 0.0010 F2, against a fold-to-fold standard deviation of 0.0118. Declaring a decisive winner would overstate the evidence, which is why logistic regression is recommended in parallel for its interpretability.

---

## Next Phase

Hyperparameter tuning, probability calibration, and a controlled retention campaign with a holdout group, which is the only way to establish whether the intervention works as distinct from whether the prediction was accurate.

---

## Author

**Gabriel Effangha**
Machine Learning Intern, AnalystLab Africa
Data Science student, IU International University of Applied Sciences

---

## Acknowledgements

Dataset published by IBM as part of its Sample Data Sets and distributed via Kaggle. Programme structure and assignment briefs by AnalystLab Africa.
