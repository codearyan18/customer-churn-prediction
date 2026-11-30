# Customer Churn Prediction

## Overview

This project aims to predict whether a telecommunications customer is likely to churn using machine learning techniques. It analyzes customer information, service subscriptions, billing details, and contract characteristics to identify customers who may be at risk of leaving the company.

The project includes exploratory data analysis, data preprocessing, model training, model evaluation, hyperparameter tuning, and an interactive Streamlit application for predicting customer churn.

## Problem Statement

Customer churn is a major challenge for telecommunication companies. Losing customers can negatively impact revenue and business growth.

The objective of this project is to develop a machine learning model that predicts customer churn and provides insights that can help businesses identify customers at risk and develop targeted retention strategies.

## Project Workflow

- Data collection and loading
- Data cleaning
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Model training
- Model comparison
- Cross-validation
- Hyperparameter tuning
- Model evaluation
- Feature importance analysis
- Business insights
- Interactive deployment using Streamlit

## Machine Learning Models

The following models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Random Forest was further optimized using GridSearchCV.

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Cross-validation

## Interactive Application

The project includes a Streamlit application that allows users to enter customer details and obtain:

- Churn prediction
- Churn probability
- Retention probability
- Risk classification
- Business recommendations

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib
- Streamlit

## Project Structure

```text
customer_churn_prediction/
├── data/
├── models/
├── notebook/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd customer_churn_prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

## Disclaimer

The churn risk categories and recommendations presented in the application are intended for demonstration purposes. They should not be considered validated business decision rules without further evaluation using real-world business requirements and data.
