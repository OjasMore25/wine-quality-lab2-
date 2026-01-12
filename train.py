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
# Dataset Information
# =========================
num_samples = df.shape[0]
num_features = df.shape[1] - 1
missing_values = df.isnull().sum().sum()

print(f"Number of samples: {num_samples}")
print(f"Number of features: {num_features}")
print(f"Missing values: {missing_values}")

# =========================
# Train-Test Split
# =========================
X = df.drop("quality", axis=1)
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# MODEL EXPERIMENT
# (Modify for each experiment)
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

# Print metrics (visible in CI logs)
print(f"MSE: {mse}")
print(f"R2 Score: {r2}")

# =========================
# Save Results
# =========================
metrics = {
    "model": model_name,
    "mse": mse,
    "r2": r2,
    "train_test_split": "80/20"
}

with open("results/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Save trained model
joblib.dump(model, "models/wine_model.pkl")
