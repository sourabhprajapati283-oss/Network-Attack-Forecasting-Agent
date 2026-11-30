
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load prepared dataset
df = pd.read_csv("data/processed/attack_counts.csv")

# Preserve original order within each source file
df = df.reset_index(drop=True)

# 2. Create lag features separately for each source file
for lag in range(1, 4):
    df[f"lag_{lag}"] = (
        df.groupby("source_file", sort=False)["attack_count"]
        .shift(lag)
    )

# Remove rows without sufficient previous observations
df = df.dropna().reset_index(drop=True)

# 3. Define features and target
X = df[["lag_1", "lag_2", "lag_3"]]
y = df["attack_count"]

# 4. Chronological 80/20 split in existing dataset order
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 5. Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 6. Generate predictions
rf_predictions = np.maximum(model.predict(X_test), 0)

# 7. Generate baseline predictions
persistence_predictions = X_test["lag_1"].to_numpy()

rolling_predictions = X_test[
    ["lag_1", "lag_2", "lag_3"]
].mean(axis=1).to_numpy()

# 8. Evaluation function
def evaluate(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4)
    }

results = {
    "Random Forest": evaluate(y_test, rf_predictions),
    "Persistence Baseline": evaluate(
        y_test, persistence_predictions
    ),
    "Rolling Mean Baseline": evaluate(
        y_test, rolling_predictions
    ),
    "Zero Baseline": evaluate(
        y_test, np.zeros(len(y_test))
    )
}

print("\nMODEL EVALUATION RESULTS")
print("=" * 45)

for name, metrics in results.items():
    print(f"\n{name}")
    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])

# 9. Save evaluation metrics
with open("data/processed/evaluation_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

# 10. Save predictions with window information
prediction_output = df.iloc[split:][
    ["window_id", "source_file"]
].copy()

prediction_output["actual_attack_count"] = y_test.to_numpy()
prediction_output["predicted_attack_count"] = rf_predictions

prediction_output["persistence_prediction"] = (
    persistence_predictions
)

prediction_output["rolling_mean_prediction"] = (
    rolling_predictions
)

prediction_output.to_csv(
    "data/processed/predictions.csv",
    index=False
)

print("\nPredictions saved successfully.")

# 11. Plot actual vs predicted values
plt.figure(figsize=(12, 6))

plt.plot(
    y_test.to_numpy(),
    label="Actual",
    linewidth=2
)

plt.plot(
    rf_predictions,
    label="Random Forest"
)

plt.plot(
    persistence_predictions,
    label="Persistence Baseline",
    alpha=0.7
)

plt.xlabel("Test window (dataset row order)")
plt.ylabel("Attack count")

plt.title("Network Attack Count Forecast Evaluation")

plt.legend()
plt.tight_layout()

plt.savefig("data/processed/forecast.png")

print("Forecast graph saved successfully.")
print("Evaluation metrics saved successfully.")
