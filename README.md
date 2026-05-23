# 📡 Iranian Telecom Customer Churn Prediction

> **A multi-model ML benchmark on real Iranian telecom data — comparing 5 classifiers with full hyperparameter tuning, class imbalance handling, and feature importance analysis.**

---

## 📌 Problem Statement

Customer churn in telecom costs companies billions annually. This project benchmarks **five machine learning classification algorithms** on a real-world Iranian telecom dataset, applies class imbalance correction, tunes the best model using exhaustive grid search, and surfaces the most predictive behavioral features driving churn.

---

## 📊 Dataset

| Property | Details |
|---|---|
| Source | [UCI Machine Learning Repository — Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) |
| Origin | Randomly collected from an Iranian telecom company |
| Records | 3,150 customers |
| Features | 14 behavioral & account-level attributes |
| Target | Binary — `Churn` (1) / `Retained` (0) |
| Class imbalance | Minority class corrected via RandomOverSampler |

### Feature Overview

| Feature | Description |
|---|---|
| Call Failure | Number of call failures |
| Complains | Whether the customer filed a complaint |
| Subscription Length | Duration of subscription (months) |
| Charge Amount | Billing amount category |
| Seconds of Use | Total call duration |
| Frequency of Use | Number of calls made |
| Frequency of SMS | Number of SMS messages sent |
| Distinct Called Numbers | Unique contacts dialed |
| Age Group | Customer age bracket |
| Tariff Plan | Subscription plan type |
| Status | Account status (active/inactive) |
| Age | Customer age |
| Customer Value | Computed value score |

---

## ⚙️ Methodology

### 1. Exploratory Data Analysis
- Null value inspection across all features
- Overlapping histograms comparing feature distributions between churned and retained customers — for every feature in the dataset

### 2. Data Splitting
```
Full dataset (shuffled)
├── Train  → 60%  (used for model fitting + oversampling)
├── Valid  → 20%  (used for model selection)
└── Test   → 20%  (used for final evaluation only)
```

### 3. Preprocessing
- **StandardScaler** — applied to normalize all features before model training
- **RandomOverSampler** — applied **only to the training set** to correct class imbalance without leaking into validation or test sets

### 4. Model Benchmark

Five classifiers trained and evaluated on the validation set:

| Model | Notes |
|---|---|
| k-Nearest Neighbors | k=6, trained on scaled features |
| Logistic Regression | Baseline linear classifier |
| Naive Bayes | GaussianNB, probabilistic baseline |
| Support Vector Machine | SVC with default RBF kernel |
| **Random Forest** ✅ | Best performer — selected for tuning |

### 5. Hyperparameter Tuning (Random Forest)

Exhaustive `GridSearchCV` with **10-fold cross-validation**:

```python
param_grid = {
    'n_estimators': [10, 100, 200, 300],
    'max_depth': [None, 3, 5, 8, 10, 20],
    'max_features': ['sqrt', 'log2', None],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}
```

Best parameters identified via grid search and applied to final test set evaluation.

### 6. Feature Importance
Ranked bar chart of Random Forest feature importances — identifies the behavioral signals most predictive of churn.

---

## 📁 Repository Structure

```
iranian-telecom-churn-prediction/
│
├── Iranian_Churn.ipynb        # Main notebook — EDA, training, evaluation
├── Customer_Churn.csv         # UCI Iranian telecom dataset
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/MOS3bb/Machine-learning-project.git
cd Machine-learning-project
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn
```

### 3. Run the notebook
```bash
jupyter notebook Iranian_Churn.ipynb
```

Or open directly in Google Colab using the badge at the top of this file.

---

## 📦 Requirements

```
pandas
numpy
matplotlib
scikit-learn>=1.3
imbalanced-learn>=0.11
jupyter
```

---

## 🔮 Future Improvements

- [ ] Add SHAP values for individual prediction explainability
- [ ] Try gradient boosting models (XGBoost, LightGBM, CatBoost)
- [ ] Add ROC-AUC curves comparing all 5 models visually
- [ ] Deploy best model as a Streamlit web app
- [ ] Apply SMOTE instead of RandomOverSampler and compare results

---

## 📚 Citation

> Jafari-Marandi, R., Denton, J., Idris, A., Smith, B. K., & Keramati, A. (2020).
> *Optimum Profit-Driven Churn Decision Making: Innovative Artificial Neural Networks in Telecom Industry.*
> Decision Support Systems.
>
> Dataset: [UCI ML Repository — Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)

---


This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
