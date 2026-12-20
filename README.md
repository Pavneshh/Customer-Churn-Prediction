
# Customer Churn Prediction System

An end-to-end Machine Learning project that predicts customer churn
for a telecom business and helps identify customers who may leave.

## Project Objective

Build a customer churn prediction system using customer demographics,
services, contract information and billing details.

The objective is to identify churn patterns, predict customer churn
and provide actionable retention recommendations.

## Dataset

IBM Telco Customer Churn Dataset

- Approximately 7,043 customer records
- 21 original columns
- Target variable: Churn
- Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Technology Stack

- Python
- MySQL
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit

## Project Workflow

1. Business Understanding
2. Data Extraction and SQL Analysis
3. Exploratory Data Analysis
4. Data Cleaning
5. Feature Engineering
6. Data Preprocessing
7. Machine Learning Model Development
8. Model Evaluation and Cross-validation
9. SHAP Explainability
10. Streamlit Deployment

## Machine Learning Models

- Logistic Regression
- Random Forest
- XGBoost

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

## Explainable AI

SHAP is used to understand global feature importance
and individual customer predictions.

## Application

Run the application:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Model Results

Add actual test-set metrics from:
reports/modeling/final_test_metrics.csv

## Project Structure

See the repository folders for notebooks, SQL scripts,
trained model, reports and application code.

## Future Improvements

- Hyperparameter optimization
- Model monitoring
- Customer retention campaign integration
- Deployment to a cloud platform