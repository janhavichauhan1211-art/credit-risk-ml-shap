# Credit Risk Prediction with Machine Learning and SHAP Interpretability

MSc Data Science dissertation, University of Essex (2026).

## Overview
This project predicts loan default using the Lending Club dataset (2007-2018) and explains the best model's predictions with SHAP, so the results are transparent enough for financial regulation.

## Data
- Source: Lending Club loan data (2007-2018)
- After keeping only loans with a final outcome (Fully Paid or Charged Off): **1,345,310 loans**, with a **19.96% default rate**
- The dataset is not included because it is too large. Download it separately and set the path in the notebook.

## Methods
- Data cleaning, missing value handling, encoding and outlier removal
- Class imbalance handled with **SMOTE** (training set only)
- 5 models compared: Logistic Regression, Decision Tree, Random Forest, XGBoost, Artificial Neural Network
- Hyperparameter tuning with randomised search and stratified cross-validation
- Evaluation: Accuracy, Precision, Recall, F1-score, ROC-AUC
- Model interpretation with **SHAP**

## Key Results
- **XGBoost** had the best results: ROC-AUC **0.706**, accuracy **80.1%**, precision **51.0%**
- Its recall was only **10.8%**, so it missed most actual defaulters. This shows that model choice in credit risk should not rely on one metric.
- SHAP showed that **interest rate, loan grade and debt-to-income ratio** were the main drivers of predicted default.

## Tools
Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, TensorFlow/Keras, SHAP, Matplotlib, Seaborn

## How to Run
1. Install the libraries: `pip install -r requirements.txt`
2. Download the Lending Club dataset and update the file path in the notebook
3. Run `credit_risk_analysis.ipynb` (written for Google Colab)

## Author
Janhavi Chauhan, MSc Data Science, University of Essex# credit-risk-ml-shap
Credit risk prediction with XGBoost and SHAP on Lending Club data
