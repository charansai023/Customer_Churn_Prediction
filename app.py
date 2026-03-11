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

    return render_template(
        "results.html",
        prediction=result,
        probability=probability_percent,
        features=features,
        importance=importance_values
    )
if __name__ == "__main__":
    app.run(debug=True)