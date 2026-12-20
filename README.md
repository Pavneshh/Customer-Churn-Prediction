# Customer Churn Prediction System

An end-to-end Machine Learning project that predicts customer churn for a telecom business. It analyzes customer behavior, identifies potential churners, and provides actionable insights to support customer retention.

**Live Application:** https://customer-churn-prediction-ixycgraetjqqzghfutfrya.streamlit.app/  
**GitHub Repository:** https://github.com/Pavneshh/Customer-Churn-Prediction

## Project Objective

The objective is to develop a customer churn prediction system using customer demographics, subscribed services, contract information, and billing details.

The system helps businesses:
- Identify customers who are likely to leave.
- Understand factors associated with customer churn.
- Analyze customer churn patterns using SQL and EDA.
- Generate customer-level churn predictions.
- Support retention decisions through actionable recommendations.

## Dataset

**IBM Telco Customer Churn Dataset**

Source: [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- 7,043 customer records
- 21 original columns
- Target variable: `Churn`
- Churn distribution: 26.54% Yes and 73.46% No.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Database | MySQL |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Application | Streamlit |
| Model Persistence | Joblib |

## Project Workflow

1. Business Understanding
2. Data Analysis Using SQL
3. Exploratory Data Analysis (EDA)
4. Data Cleaning and Preprocessing
5. Feature Engineering
6. Model Development
7. Cross-validation and Model Comparison
8. Hyperparameter Tuning
9. Model Evaluation
10. Model Explainability Using SHAP
11. Streamlit Application Development and Deployment

## Machine Learning Models

The following classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Random Forest was selected as the final model after model comparison and hyperparameter tuning.

**Hyperparameter Optimization:** RandomizedSearchCV with 3-fold Stratified Cross-validation.

## Model Performance

Final test-set performance of the tuned Random Forest model:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 76.93% |
| Precision | 54.78% |
| Recall | 75.13% |
| F1-Score | 63.36% |
| ROC-AUC | 84.13% |
| PR-AUC | 64.33% |

The classification threshold was selected using validation data (0.49), not the test set.

The model identified approximately 75% of actual churn customers in the test set, making recall an important metric for this retention-focused problem.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to interpret model predictions.

The project includes:
- Global feature importance analysis.
- SHAP summary plots.
- Individual customer prediction explanations.

These explanations help understand which features influence model predictions. They indicate model associations, not causal relationships.

## Streamlit Application

The deployed application provides:

- **Single Customer Prediction:** Enter customer details and get a churn prediction with probability.
- **Bulk Prediction:** Upload a CSV file to predict churn for multiple customers.
- **Risk Categorization:** View illustrative Low, Medium, and High risk categories.
- **Retention Recommendations:** Get rule-based recommendations based on customer information.
- **Downloadable Reports:** Download bulk prediction results as a CSV file.

**Live Demo:** https://customer-churn-prediction-ixycgraetjqqzghfutfrya.streamlit.app/

Note: Risk categories are illustrative probability bands and have not been independently calibrated. Retention recommendations are rule-based.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_churn_model.joblib
│   └── best_churn_model_v2.joblib
│
├── notebooks/
│   ├── 01_business_understanding.ipynb
│   ├── 02_advanced_eda.ipynb
│   ├── 03_data_preparation_and_modeling.ipynb
│   ├── 04_model_explainability.ipynb
│   └── 05_hyperparameter_tuning.ipynb
│
├── reports/
│   ├── eda/
│   ├── modeling/
│   └── shap/
│
├── sql/
│   └── data_analysis.sql
│
├── requirements.txt
└── README.md
```

## Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/Pavneshh/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app/app.py
```

The application will open in your browser.

## Future Improvements

- Model performance monitoring and drift detection.
- Probability calibration for more reliable risk estimates.
- Integration with customer retention campaign systems.
- Automated model retraining using new customer data.
- Improved business-focused dashboards and reporting.

## Author

**Pavnesh**

GitHub: https://github.com/Pavneshh