# Telco Customer Churn Prediction

An end-to-end machine learning project that predicts customer churn for a telecom company using classification models, with a focus on **recall** — correctly catching as many actual churners as possible.

## 📊 Dataset

- Source: [Telco Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- ~7,000 customer records with demographic, account, and service usage details
- Target variable: `Churn` (Yes/No)

## 🔍 Exploratory Data Analysis

**Correlation Heatmap**

Checked correlations between key numeric features (`SeniorCitizen`, `tenure`, `MonthlyCharges`) to understand relationships before modeling. No strong multicollinearity was found among these features, so all were retained.

**Churn by Contract Type**

Contract type turned out to be one of the strongest churn indicators in the dataset:

| Contract Type | Churn Rate |
|---|---|
| Month-to-month | 42.7% |
| One year | 11.3% |
| Two year | 2.8% |

Customers on flexible, no-commitment contracts churn at more than **15x** the rate of customers on two-year contracts — a clear signal that contract length is a major retention lever.

**Churn by Tenure**

Grouped customers into tenure buckets (0-1yr, 1-2yr, 2-4yr, 4-5yr, 5-6yr) to visualize how churn risk shifts over a customer's lifecycle. Churn is heavily concentrated among newer customers, with risk dropping off substantially the longer a customer stays — reinforcing the value of strong onboarding and early-tenure retention efforts. (This bucketed feature was used for visualization only and excluded from the model in favor of the raw numeric `tenure` column.)

## 🔧 Approach

**Preprocessing**
- Dropped non-predictive `customerID` column
- Label-encoded binary categorical columns (gender, Partner, Dependents, etc.)
- One-hot encoded multi-category columns (Contract, PaymentMethod, InternetService, etc.)
- Handled missing values in `TotalCharges` using median imputation (fit on training data only)
- Outlier handling on `TotalCharges` using IQR clipping
- Feature scaling with `StandardScaler` — fitted only on training data to avoid data leakage

**Models Compared**

| Model | Notes |
|---|---|
| Logistic Regression (balanced) | Best recall — selected as final model |
| Gaussian Naive Bayes | Baseline comparison |
| Random Forest (balanced) | Tree-based comparison |

**Why Recall?**

In churn prediction, missing an actual churner (false negative) is more costly than a false alarm — so recall was prioritized over raw accuracy. The selected Logistic Regression model significantly reduced missed churners compared to a standard approach.

## 📁 Files

| File | Description |
|---|---|
| `CHURN_PREDICTION.ipynb` | Full notebook — EDA, preprocessing, model training & evaluation |
| `churn_prediction_model.pkl` | Trained Logistic Regression model |
| `scaler.pkl` | Fitted StandardScaler for numeric features |
| `model_columns.pkl` | Column order used during training (for consistent inference) |

## 🚀 Tech Stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn

## 📈 Key Results

- Compared 3 classification models with a focus on recall for the minority (churn) class
- Identified contract type and tenure as top churn drivers through EDA — month-to-month customers churn at over 15x the rate of two-year contract customers
- Feature importance analysis confirmed contract type, tenure, and monthly charges as leading predictors
- Final model saved with scaler and column order for reproducible inference

## 🔮 Next Steps

- FastAPI `/predict` endpoint for serving the model

---
*Built as part of my data science portfolio.*
