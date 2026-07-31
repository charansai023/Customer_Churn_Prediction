from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    CreditScore = float(request.form["CreditScore"])
    Age = int(request.form["Age"])
    Tenure = int(request.form["Tenure"])
    Balance = float(request.form["Balance"])
    NumOfProducts = int(request.form["NumOfProducts"])
    HasCrCard = int(request.form["HasCrCard"])
    IsActiveMember = int(request.form["IsActiveMember"])
    EstimatedSalary = float(request.form["EstimatedSalary"])

    data = [[CreditScore, Age, Tenure, Balance,
             NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary]]

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)
    prob = model.predict_proba(data_scaled)[0][1]

    probability_percent = round(prob * 100, 2)

    if prediction[0] == 1:
        result = "Customer likely to churn"
    else:
        result = "Customer will stay"

    features = [
        "CreditScore","Age","Tenure","Balance",
        "NumOfProducts","HasCrCard","IsActiveMember","EstimatedSalary"
    ]

    importance_values = model.feature_importances_.tolist()

    # =========================
    # STRATEGIC SUGGESTIONS
    # (rule-based, mapped to feature importance + customer values)
    # =========================
    strategy_rules = {
        "IsActiveMember": {
            "condition": IsActiveMember == 0,
            "suggestion": "Customer is inactive — launch a re-engagement campaign with personalized offers, app push notifications, or loyalty rewards to boost activity."
        },
        "NumOfProducts": {
            "condition": NumOfProducts <= 1,
            "suggestion": "Customer holds only one product — cross-sell complementary banking products (credit cards, fixed deposits, insurance) to increase stickiness."
        },
        "Balance": {
            "condition": Balance == 0 or Balance < 1000,
            "suggestion": "Low or zero account balance detected — offer balance-building incentives such as cashback on deposits or minimum-balance fee waivers."
        },
        "CreditScore": {
            "condition": CreditScore < 600,
            "suggestion": "Low credit score — provide credit-improvement guidance or financial counseling to strengthen customer trust and reduce risk perception."
        },
        "Age": {
            "condition": Age > 50,
            "suggestion": "Older customer segment — offer retirement planning, wealth management, or senior-focused banking benefits to improve retention."
        },
        "Tenure": {
            "condition": Tenure < 2,
            "suggestion": "Newer customer (short tenure) — strengthen onboarding experience with welcome offers and dedicated relationship manager support."
        },
        "EstimatedSalary": {
            "condition": EstimatedSalary < 50000,
            "suggestion": "Lower income bracket — recommend budget-friendly savings plans and low-fee account options to improve customer satisfaction."
        },
        "HasCrCard": {
            "condition": HasCrCard == 0,
            "suggestion": "Customer has no credit card — pitch a tailored credit card offer with introductory benefits to deepen the banking relationship."
        }
    }

    # Rank features by importance, descending
    ranked_features = sorted(
        zip(features, importance_values), key=lambda x: x[1], reverse=True
    )

    suggestions = []
    for feature_name, _ in ranked_features:
        rule = strategy_rules.get(feature_name)
        if rule and rule["condition"]:
            suggestions.append(rule["suggestion"])
        if len(suggestions) == 3:
            break

    if not suggestions:
        suggestions.append(
            "Customer profile is currently healthy across key churn drivers — maintain "
            "consistent engagement through regular check-ins and loyalty perks."
        )

    return render_template(
        "results.html",
        prediction=result,
        probability=probability_percent,
        features=features,
        importance=importance_values,
        suggestions=suggestions
    )
if __name__ == "__main__":
    app.run(debug=True)
