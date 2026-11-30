
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv("data/processed/predictions.csv")

actual = df["actual_attack_count"]
predicted = df["predicted_attack_count"]
zero_prediction = np.zeros(len(actual))

print("MODEL vs ZERO BASELINE")
print("----------------------")
print("Model MAE:", round(mean_absolute_error(actual, predicted), 4))
print("Zero baseline MAE:", round(mean_absolute_error(actual, zero_prediction), 4))
print("Model RMSE:", round(np.sqrt(mean_squared_error(actual, predicted)), 4))
print("Zero baseline RMSE:", round(np.sqrt(mean_squared_error(actual, zero_prediction)), 4))

print("\nActual non-zero attack windows:", int((actual > 0).sum()))
print("Predicted non-zero attack windows:", int((predicted > 0).sum()))
