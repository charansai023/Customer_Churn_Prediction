# Customer Churn Prediction System

## Overview

The **Customer Churn Prediction System** is a Machine Learning-based web application that predicts whether a bank customer is likely to leave (churn) or remain with the bank. The application uses an **Extreme Gradient Boosting (XGBoost)** classification model trained on historical customer data and provides the predicted churn probability along with personalized customer retention strategies.

The project aims to help banks identify customers at high risk of churn so that proactive retention measures can be implemented.

---

# Features

- Predicts whether a customer is likely to churn.
- Displays churn probability as a percentage.
- Generates personalized customer retention suggestions.
- Shows feature importance used by the model.
- Interactive and user-friendly web interface.
- Fast real-time predictions using Flask.
- Machine Learning model trained using XGBoost.

---

# Dataset

Dataset Used:

**Customer-Churn-Records.csv**

The dataset contains historical banking customer information including demographic details, account information, and churn labels.

Target Variable:

- **Exited**
  - 0 → Customer stays
  - 1 → Customer churns

---

# Features Used

The final model is trained using the following 8 features:

| Feature | Description |
|----------|-------------|
| CreditScore | Customer credit score |
| Age | Customer age |
| Tenure | Number of years as a customer |
| Balance | Current account balance |
| NumOfProducts | Number of banking products owned |
| HasCrCard | Whether customer owns a credit card |
| IsActiveMember | Whether customer is an active member |
| EstimatedSalary | Estimated annual salary |

---

# Technologies Used

### Programming Language

- Python 3.x

### Machine Learning

- XGBoost
- Scikit-learn
- Pandas
- NumPy

### Web Framework

- Flask

### Visualization

- Matplotlib

### Model Serialization

- Joblib

---

# Project Structure

```
Customer-Churn-Prediction/
│
├── app.py
├── churn_model.pkl
├── scaler.pkl
├── Customer-Churn-Records.csv
├── requirements.txt
│
├── templates/
│   ├── index.html
│   └── results.html
│
├── static/
│   ├── style.css
│   └── images/
│
├── train_model.py
│
└── README.md
```

---

# Machine Learning Workflow

## Step 1: Load Dataset

The dataset is loaded using Pandas.

```python
df = pd.read_csv("Customer-Churn-Records.csv")
```

---

## Step 2: Feature Selection

Only the following features are used for training:

- CreditScore
- Age
- Tenure
- Balance
- NumOfProducts
- HasCrCard
- IsActiveMember
- EstimatedSalary

---

## Step 3: Train-Test Split

The dataset is divided into:

- 80% Training Data
- 20% Testing Data

---

## Step 4: Feature Scaling

StandardScaler is applied to normalize numerical features.

```python
scaler = StandardScaler()
```

---

## Step 5: Model Training

An XGBoost Classifier is used with optimized hyperparameters.

```python
model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42
)
```

---

## Step 6: Model Evaluation

The trained model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC Curve
- ROC-AUC Score
- Confusion Matrix

---

## Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | **79.55%** |
| Precision | **50%** |
| Recall | **70%** |
| F1 Score | **58%** |
| ROC-AUC | **0.851** |

These results indicate that the model performs well in identifying customers who are likely to churn while maintaining good overall classification performance.

---

# Web Application Workflow

1. User enters customer information.
2. Flask receives the input.
3. Input values are standardized using the saved scaler.
4. The trained XGBoost model predicts:
   - Churn class
   - Churn probability
5. The application displays:
   - Prediction result
   - Churn probability
   - Feature importance
   - Personalized retention strategies

---

# Input Parameters

The application accepts the following customer information:

- Credit Score
- Age
- Tenure
- Balance
- Number of Products
- Has Credit Card
- Active Member
- Estimated Salary

---

# Prediction Output

The application displays:

- Customer likely to churn / Customer will stay
- Churn probability (%)
- Important influencing features
- Strategic customer retention suggestions

---

# Installation

Clone the repository

```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
```

Move into the project directory

```bash
cd customer-churn-prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

# Required Python Libraries

```text
Flask
pandas
numpy
scikit-learn
xgboost
matplotlib
joblib
```

---

# Future Improvements

Possible enhancements include:

- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Support for additional customer features.
- SHAP-based explainable AI visualizations.
- User authentication and prediction history.
- Database integration for storing customer predictions.
- Cloud deployment using AWS, Azure, or Heroku.
- REST API support for third-party integration.

---

# Applications

This project can be used in:

- Banking
- Financial Institutions
- Insurance Companies
- Telecommunications
- Subscription-Based Businesses
- Customer Relationship Management (CRM)

---

# Author

**Developer:** *Charan Sai*

Bachelor of Computer Applications (BCA)

Machine Learning & Web Development Project

---

# License

This project is developed for educational and research purposes.

Feel free to modify and extend it for learning or academic projects.
