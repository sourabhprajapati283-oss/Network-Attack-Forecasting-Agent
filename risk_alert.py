
import pandas as pd
from pathlib import Path

# File paths
predictions_file = Path("data/processed/predictions.csv")
attack_counts_file = Path("data/processed/attack_counts.csv")
output_file = Path("data/processed/risk_alerts.csv")

# Load datasets
predictions = pd.read_csv(predictions_file)
attack_counts = pd.read_csv(attack_counts_file)

# Create lag features separately for each source file
grouped = attack_counts.groupby("source_file")["attack_count"]

attack_counts["lag_1"] = grouped.shift(1)
attack_counts["lag_2"] = grouped.shift(2)
attack_counts["lag_3"] = grouped.shift(3)

# Remove rows without all three previous values
data = attack_counts.dropna(
    subset=["lag_1", "lag_2", "lag_3"]
).reset_index(drop=True)

# Same 80/20 training split used by train_model.py
train_size = int(len(data) * 0.80)

# Calculate thresholds using training attack counts only
training_counts = data["attack_count"].iloc[:train_size]

medium_threshold = training_counts.quantile(0.75)
high_threshold = training_counts.quantile(0.90)

# Risk classification
def classify_risk(prediction):
    if prediction >= high_threshold:
        return "HIGH"
    elif prediction >= medium_threshold:
        return "MEDIUM"
    else:
        return "LOW"

predictions["risk_level"] = predictions[
    "predicted_attack_count"
].apply(classify_risk)

# Alert messages
predictions["alert_message"] = predictions["risk_level"].map({
    "LOW": "Normal monitoring",
    "MEDIUM": "Caution: review network activity",
    "HIGH": "Warning: investigate network activity"
})

# Save alerts
output_file.parent.mkdir(parents=True, exist_ok=True)
predictions.to_csv(output_file, index=False)

# Display results
print("NETWORK ATTACK EARLY-WARNING SYSTEM")
print("===================================")

print(f"Windows evaluated: {len(predictions)}")
print(f"Training windows: {train_size}")
print(f"Medium threshold: {medium_threshold:.2f}")
print(f"High threshold: {high_threshold:.2f}")

print("\nRisk summary:")
print(predictions["risk_level"].value_counts())

print("\nSample alerts:")
print(predictions[[
    "actual_attack_count",
    "predicted_attack_count",
    "risk_level",
    "alert_message"
]].head(10).to_string(index=False))

print(f"\nAlerts saved to: {output_file}")
