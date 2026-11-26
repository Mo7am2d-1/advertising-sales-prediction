"""Advertising sales prediction: linear regression vs random forest.

Dataset: Advertising.csv from the ISLR book (200 markets; TV, radio and
newspaper ad budgets vs product sales).
We train a linear regression and a random forest regressor and compare
them on a held-out test split.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# 1. Load the data (first column is just an index)
df = pd.read_csv("Advertising.csv", index_col=0)
print(f"Loaded {len(df)} rows, columns: {list(df.columns)}")

X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# 2. Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train two models and compare
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, model) in zip(axes, models.items()):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    print(f"{name:18s} R2: {r2:.3f}   RMSE: {rmse:.3f}")
    ax.scatter(y_test, pred, alpha=0.7)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set_xlabel("actual sales")
    ax.set_ylabel("predicted sales")
    ax.set_title(f"{name}\nR2={r2:.3f}, RMSE={rmse:.3f}")

plt.tight_layout()
plt.savefig("results.svg", dpi=120)
print("Saved results.svg\n")

# 4. What the linear model learned
lr = models["Linear Regression"]
print("Linear regression coefficients:")
for feat, coef in zip(X.columns, lr.coef_):
    print(f"  {feat:10s} {coef:+.4f}")
