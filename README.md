# Credit Card Fraud Detection

A machine learning pipeline to detect fraudulent credit card transactions using real anonymised bank data.

## Problem Statement
Credit card fraud costs the global financial industry billions annually. Every bank and payment processor needs automated systems to flag suspicious transactions in real time — this project builds and compares two such models.

## Dataset
- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions from European cardholders
- **Fraud rate:** 0.17% (492 fraud cases out of 284,807)

## Approach
1. **Exploratory Data Analysis** — visualised class imbalance, transaction amount distributions, and feature correlations
2. **Preprocessing** — scaled Amount and Time features using StandardScaler
3. **SMOTE** — generated synthetic fraud cases to fix severe class imbalance (492 → 227,451 fraud cases in training)
4. **Model Training** — trained and compared Logistic Regression and Random Forest
5. **Evaluation** — compared models using Precision, Recall, F1-Score, and ROC-AUC

## Results

| Model | Precision | Recall | F1-Score | ROC-AUC | False Alarms |
|-------|-----------|--------|----------|---------|--------------|
| Logistic Regression | 0.06 | 0.92 | 0.11 | 0.9464 | 1,458 |
| Random Forest | **0.82** | **0.82** | **0.82** | **0.9080** | **17** |

**Winner: Random Forest** — dramatically fewer false alarms (17 vs 1,458) while maintaining strong fraud detection.

## Key Findings
- Fraudulent transactions average €122 vs €88 for legitimate — fraudsters extract more value per transaction
- Class imbalance (0.17% fraud) makes accuracy a misleading metric — a model predicting everything as legitimate would score 99.83% accuracy but catch zero fraud
- SMOTE oversampling was critical — without it models ignore the minority fraud class entirely

## How to Run
```bash
git clone https://github.com/zain-commits/fraud-detection-model.git
cd fraud-detection-model
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project folder, then open `fraud_detection.ipynb` in VS Code or Jupyter.

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, Matplotlib, Seaborn, Jupyter