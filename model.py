import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import roc_curve, auc
from xgboost import XGBClassifier, plot_importance
import matplotlib.pyplot as plt

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("Customer-Churn-Records.csv")

# =========================
# NEW: FEATURE ENGINEERING
# =========================
df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)

# =========================
# NEW: ENCODE CATEGORICAL
# =========================
df = pd.get_dummies(df, columns=["Geography", "Gender","Card Type"], drop_first=True)

# =========================
# DEFINE FEATURES & TARGET
# =========================
X = df.drop(columns=[
    "Exited",
    "CustomerId",
    "Surname",
    "Complain",
    "Satisfaction Score",
    "Point Earned"
]) # FIXED
y = df["Exited"]

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(df.dtypes)
# =========================
# SCALING
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# NEW: HANDLE IMBALANCE
# =========================
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

# =========================
# NEW: IMPROVED MODEL
# =========================
model = XGBClassifier(
    n_estimators=500,          # increased
    learning_rate=0.03,        # slightly reduced
    max_depth=5,               # reduced to prevent overfitting
    subsample=0.8,             # NEW
    colsample_bytree=0.8,      # NEW
    scale_pos_weight=scale_pos_weight,  # NEW (VERY IMPORTANT)
    random_state=42
)

# =========================
# TRAIN
# =========================
model.fit(X_train, y_train)

# =========================
# PREDICT
# =========================
pred = model.predict(X_test)

# =========================
# EVALUATION
# =========================
print("Accuracy:", accuracy_score(y_test, pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred))
print("\nClassification Report:\n", classification_report(y_test, pred))

# =========================
# ROC CURVE
# =========================
y_prob = model.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# =========================
# FEATURE IMPORTANCE
# =========================
plot_importance(model)
plt.title("Feature Importance")
plt.show()

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model Saved")

