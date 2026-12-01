# Credit Risk Classification & Model Validation via Logistic Regression

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EconUttam/Credit-Risk-Classification-via-Logistic-Regression/blob/main/Credit_Risk_Modelling_Project.ipynb)

## 📌 Project Overview
This repository contains an end-to-end credit risk modeling and validation framework built on the **South German Credit Dataset** (UCI Machine Learning Repository, $N = 1,000$). The project evaluates applicant risk profiles using an interpretable **Logistic Regression** pipeline, incorporating exploratory data analysis (EDA), leak-free preprocessing (`ColumnTransformer` + `Pipeline`), validation-based decision threshold selection, formal odds-ratio inference, 5-fold stratified cross-validation, probability calibration checks, and challenger benchmarking against **Random Forest** and **Gradient Boosting**.

* **Target Variable:** `default_risk` (`1` = Recorded Bad Risk [30%], `0` = Recorded Good Risk [70%])
* **Primary Model Retained:** Logistic Regression (selected for cross-validation stability and direct coefficient interpretability)

---

## 📊 Key Highlights & Results

### 1. Statistical Inference Highlights (`statsmodels`, $N = 800$)
Estimated on the 800-observation training sample ($\text{McFadden Pseudo-}R^2 = 0.1427$, $\text{Log-Likelihood} = -418.97$):
* **Loan Duration:** Statistically significant positive association with bad credit risk ($\text{OR} = 1.037, p < 0.001$). Each additional month is associated with ~3.7% higher odds of bad-risk classification, holding other borrower attributes constant.
* **Credit History & Savings Status:** More favorable credit-history categories (codes 3 and 4) and higher recorded savings tiers (codes 3–5) significantly lower the odds of bad-risk classification relative to their reference categories ($p < 0.05$).
* **Credit Amount & Age:** Not statistically significant at the 5% level conditional on loan duration, credit history, and savings.

### 2. Held-Out Test Set Performance ($N = 200$)
To address the 70:30 class imbalance, a probability threshold of **0.34** was selected on validation data (requiring $\ge 50\%$ bad-risk recall while maximizing precision) prior to held-out test evaluation:

| Metric | Baseline (Threshold 0.50) | Final Model (Threshold 0.34) | Notes / Interpretation |
| :--- | :---: | :---: | :--- |
| **Accuracy** | 73.0% | **67.0%** | Expected trade-off from prioritizing bad-risk detection |
| **Precision (Bad Risk)** | 60.7% | **45.6%** | Share of flagged applicants actually labeled bad risk |
| **Recall (Bad Risk)** | 28.3% | **51.7%** | **+82.7% relative increase** in detecting actual bad-risk cases |
| **F1-Score** | 38.6% | **48.4%** | Harmonic mean of bad-risk precision and recall |
| **ROC-AUC** | 0.698 | **0.698** | Rank discrimination across thresholds |
| **Gini Coefficient** | 0.395 | **0.395** | Standard credit-scoring rescaling ($2 \times \text{AUC} - 1$) |
| **Brier Score** | 0.191 | **0.191** | Probability calibration (beats 0.210 naive base-rate benchmark) |

### 3. Cross-Validation & Challenger Benchmarking
To verify out-of-sample stability and test whether non-linear tree ensembles add material lift, Logistic Regression was compared against Random Forest and Gradient Boosting under identical preprocessing and splits:

| Model | 5-Fold CV ROC-AUC (Mean ± SD) | Test ROC-AUC | Test Gini | Test Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Primary)** | **0.727 ± 0.012** | 0.698 | 0.395 | 0.191 |
| **Random Forest (Challenger 1)** | 0.723 ± 0.037 | **0.714** | **0.429** | 0.188 |
| **Gradient Boosting (Challenger 2)** | 0.715 ± 0.031 | 0.707 | 0.415 | **0.185** |

* **Model Selection Verdict:** Logistic Regression achieved the highest 5-fold CV mean ROC-AUC (`0.727`) with roughly one-third the fold-to-fold variance of Random Forest (`± 0.037`) and Gradient Boosting (`± 0.031`). Because the small test-set gains from tree ensembles fall within single-split sampling variability on $N = 1,000$, Logistic Regression is retained for superior stability and transparent coefficient inference.

---

## 📁 Repository Structure

```text
├── Credit_Risk_Modelling_Project.ipynb    # Main Python Jupyter notebook (executed in Colab)
├── Credit_Risk_Final_Report.pdf           # Comprehensive 14-Page Project & Model Validation Report
├── credit_risk_executive_summary.pdf      # 1-Page Executive Summary PDF
├── README.md                              # Repository documentation
└── LICENSE                                # Project license
