"""
train_model.py
Run this ONCE to train the XGBoost model and save it as model.pkl
Usage: python train_model.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics
import pickle

# ── 1. Load Boston dataset from original source ──────────────────────────────
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX",
    "RM", "AGE", "DIS", "RAD", "TAX",
    "PTRATIO", "B", "LSTAT",
]

df = pd.DataFrame(data, columns=FEATURE_NAMES)
df["price"] = target

# ── 2. Split ──────────────────────────────────────────────────────────────────
X = df.drop("price", axis=1)
Y = df["price"]
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2
)

# ── 3. Train ──────────────────────────────────────────────────────────────────
model = XGBRegressor()
model.fit(X_train, Y_train)

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
train_preds = model.predict(X_train)
test_preds  = model.predict(X_test)

print("=== Training set ===")
print(f"  R²  : {metrics.r2_score(Y_train, train_preds):.4f}")
print(f"  MAE : {metrics.mean_absolute_error(Y_train, train_preds):.4f}")

print("=== Test set ===")
print(f"  R²  : {metrics.r2_score(Y_test, test_preds):.4f}")
print(f"  MAE : {metrics.mean_absolute_error(Y_test, test_preds):.4f}")

# ── 5. Save model ─────────────────────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅  model.pkl saved successfully!")
