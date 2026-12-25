"""Train and compare models to predict student final marks.

Uses NumPy, pandas and scikit-learn. Models: Linear Regression,
Decision Tree and Random Forest. Best model (by R2) is saved.
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["study_hours", "attendance_pct", "previous_marks",
            "sleep_hours", "assignments_pct"]

df = pd.read_csv("data/student_results.csv")
X = df[FEATURES].to_numpy()
y = df["final_marks"].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 0, 100)
    results[name] = {
        "model": model, "pred": pred,
        "mae": mean_absolute_error(y_test, pred),
        "rmse": mean_squared_error(y_test, pred) ** 0.5,
        "r2": r2_score(y_test, pred),
    }
    print(f"{name}: MAE={results[name]['mae']:.2f} marks, "
          f"RMSE={results[name]['rmse']:.2f}, R2={results[name]['r2']:.3f}")

best = max(results, key=lambda n: results[n]["r2"])
print(f"\nBest model: {best}")

# Which feature matters most? (Random Forest importance)
rf = results["Random Forest"]["model"]
for feature, importance in sorted(
        zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feature}: {importance:.1%}")

with open("model.pkl", "wb") as f:
    pickle.dump(results[best]["model"], f)

plt.figure(figsize=(7, 6))
plt.scatter(y_test, results[best]["pred"], alpha=0.5)
plt.plot([0, 100], [0, 100], "r--")
plt.xlabel("Actual final marks")
plt.ylabel("Predicted final marks")
plt.title(f"Actual vs Predicted — {best}")
plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("Saved model.pkl and results.png")
