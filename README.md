# Customer Churn Prediction with SHAP

End-to-end machine learning pipeline predicting customer churn with **94% AUC**, featuring SHAP explainability for business stakeholders and MLflow experiment tracking.

## Features
- XGBoost classifier with hyperparameter tuning
- SHAP values for model explainability (bar + waterfall plots)
- MLflow experiment tracking and model registry
- Business-ready visualizations for non-technical stakeholders

## Tech Stack
`Python` `XGBoost` `SHAP` `MLflow` `Scikit-learn` `Pandas` `Matplotlib` `Seaborn`

## Results
- **AUC:** 94%
- **Key drivers:** Contract type, tenure, monthly charges
- SHAP dashboard highlights top churn risk factors per customer

## Setup
```bash
pip install xgboost shap mlflow scikit-learn pandas matplotlib seaborn jupyter
jupyter notebook "Customer Churn Prediction with SHAP.ipynb"
```

## Project Structure
```
├── Customer Churn Prediction with SHAP.ipynb   # Main notebook
├── xgboost_churn_model.pkl                      # Saved model
├── shap_bar.png                                 # SHAP feature importance
├── shap_waterfall.png                           # SHAP waterfall plot
└── model_evaluation.png                         # ROC curve & metrics
```

---
Built by [Shiven Paudyal (Neo)](https://github.com/shivenpaudyal9)
