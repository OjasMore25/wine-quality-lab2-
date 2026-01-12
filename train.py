import os
import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# Load Dataset
# =========================
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=";")

# =========================
# Dataset Info
# =========================
print(f"Number of samples: {df.shape[0]}")
print(f"Number of features: {df.shape[1] - 1}")
print(f"Missing values: {df.isnull().sum().sum()}")

# =========================
# Train-Test Split
# =========================
X = df.drop("quality", axis=1)
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Model
# =========================
model_name = "Linear Regression"
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# Evaluation
# =========================
preds = model.predict(X_test)
mse = mean_squared_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"MSE: {mse}")
print(f"R2 Score: {r2}")

# =========================
# Create directories (CI FIX)
# =========================
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# =========================
# Save outputs
# =========================
with open("results/metrics.json", "w") as f:
    json.dump({
        "model": model_name,
        "mse": mse,
        "r2": r2
    }, f, indent=2)

joblib.dump(model, "models/wine_model.pkl")
