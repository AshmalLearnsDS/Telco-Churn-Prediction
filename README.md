# Telco Customer Churn Prediction

An end-to-end machine learning project that predicts customer churn for a telecom company using classification models, with a focus on **recall** — correctly catching as many actual churners as possible.

## 📊 Dataset

- Source: [Telco Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- ~7,000 customer records with demographic, account, and service usage details
- Target variable: `Churn` (Yes/No)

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
- Feature importance analysis identified the top drivers of churn (e.g. contract type, tenure, monthly charges)
- Final model saved with scaler and column order for reproducible inference

## 🔮 Next Steps

- FastAPI `/predict` endpoint for serving the model

---
*Built as part of my data science portfolio.*
