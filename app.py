
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Network Attack Forecasting Agent",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Network Attack Forecasting Agent")
st.caption("AI-powered network attack count forecasting prototype")

# ==========================================
# 2. FILE PATHS
# ==========================================

processed_dir = Path("data/processed")

alerts_file = processed_dir / "risk_alerts.csv"
metrics_file = processed_dir / "evaluation_metrics.json"

# ==========================================
# 3. CHECK AND LOAD FILES
# ==========================================

if not alerts_file.exists():
    st.error("Risk alerts file not found.")
    st.info("Run this command in the terminal: python3 risk_alert.py")
    st.stop()

if not metrics_file.exists():
    st.error("Evaluation metrics file not found.")
    st.info("Run this command in the terminal: python3 train_model.py")
    st.stop()

try:
    df = pd.read_csv(alerts_file)

    with open(metrics_file, "r") as file:
        metrics = json.load(file)

except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()

# ==========================================
# 4. DATA VALIDATION
# ==========================================

required_columns = [
    "actual_attack_count",
    "predicted_attack_count",
    "risk_level"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

required_models = [
    "Random Forest",
    "Persistence Baseline",
    "Rolling Mean Baseline",
    "Zero Baseline"
]

missing_models = [
    model for model in required_models
    if model not in metrics
]

if missing_models:
    st.error(f"Missing model metrics: {missing_models}")
    st.stop()

required_metrics = ["MAE", "RMSE"]

for model in required_models:
    for metric in required_metrics:
        if metric not in metrics[model]:
            st.error(f"{metric} is missing for {model}.")
            st.stop()

# Remove rows with invalid risk categories
df["risk_level"] = df["risk_level"].astype(str).str.upper().str.strip()

valid_risks = ["LOW", "MEDIUM", "HIGH"]

df = df[df["risk_level"].isin(valid_risks)].copy()

if df.empty:
    st.error("No valid alert records are available.")
    st.stop()

# ==========================================
# 5. RISK MONITORING OVERVIEW
# ==========================================

st.subheader("Risk Monitoring Overview")

total = len(df)

high = int((df["risk_level"] == "HIGH").sum())
medium = int((df["risk_level"] == "MEDIUM").sum())
low = int((df["risk_level"] == "LOW").sum())

c1, c2, c3, c4 = st.columns(4)

c1.metric("Test Windows", total)
c2.metric("High Risk", high)
c3.metric("Medium Risk", medium)
c4.metric("Low Risk", low)

# ==========================================
# 6. MODEL PERFORMANCE COMPARISON
# ==========================================

st.subheader("Model Performance Comparison")

model_names = [
    "Random Forest",
    "Persistence Baseline",
    "Rolling Mean Baseline",
    "Zero Baseline"
]

mae_values = [
    metrics[model]["MAE"]
    for model in model_names
]

rmse_values = [
    metrics[model]["RMSE"]
    for model in model_names
]

comparison = pd.DataFrame({
    "Model": model_names,
    "MAE": mae_values,
    "RMSE": rmse_values
})

st.dataframe(
    comparison.style.format({
        "MAE": "{:.2f}",
        "RMSE": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

# Identify best models
best_mae_model = comparison.loc[
    comparison["MAE"].idxmin(), "Model"
]

best_rmse_model = comparison.loc[
    comparison["RMSE"].idxmin(), "Model"
]

st.info(
    f"Best MAE: {best_mae_model} | "
    f"Best RMSE: {best_rmse_model}"
)

# ==========================================
# 7. ACTUAL VS PREDICTED GRAPH
# ==========================================

st.subheader("Actual vs Predicted Attack Counts")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    df["actual_attack_count"].values,
    label="Actual Attack Count",
    linewidth=1.5
)

ax.plot(
    df["predicted_attack_count"].values,
    label="Random Forest Prediction",
    linewidth=1.2
)

if "persistence_prediction" in df.columns:
    ax.plot(
        df["persistence_prediction"].values,
        label="Persistence Baseline",
        linewidth=1,
        alpha=0.7
    )

ax.set_xlabel("Test Window (Row Order)")
ax.set_ylabel("Attack Count")
ax.set_title("Actual vs Predicted Attack Counts")

ax.legend()
ax.grid(alpha=0.3)

st.pyplot(fig)
plt.close(fig)

# ==========================================
# 8. RISK DISTRIBUTION
# ==========================================

st.subheader("Risk Distribution")

risk_order = ["LOW", "MEDIUM", "HIGH"]

risk_counts = (
    df["risk_level"]
    .value_counts()
    .reindex(risk_order, fill_value=0)
)

fig, ax = plt.subplots(figsize=(9, 4))

bars = ax.bar(
    risk_counts.index,
    risk_counts.values,
    width=0.6
)

# Display exact count above each bar
ax.bar_label(bars, fmt="%d", padding=5)

ax.set_title("Number of Alerts by Risk Level")
ax.set_xlabel("Risk Level")
ax.set_ylabel("Number of Alerts")

# Start y-axis at zero
ax.set_ylim(0, max(risk_counts.max() * 1.15, 1))

ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

st.pyplot(fig)
plt.close(fig)

# Display exact risk counts
st.write("Risk category counts:")

risk_summary = pd.DataFrame({
    "Risk Level": risk_counts.index,
    "Number of Alerts": risk_counts.values
})

st.dataframe(
    risk_summary,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# 9. SEARCH AND FILTER ALERTS
# ==========================================

st.subheader("Search and Filter Alerts")

risk_filter = st.selectbox(
    "Select Risk Level",
    ["ALL", "HIGH", "MEDIUM", "LOW"]
)

if risk_filter == "ALL":
    filtered_df = df.copy()
else:
    filtered_df = df[
        df["risk_level"] == risk_filter
    ].copy()

st.write(f"Showing {len(filtered_df)} alert records")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# 10. DOWNLOAD ALERT REPORT
# ==========================================

st.subheader("Download Report")

csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Alert Report (CSV)",
    data=csv_data,
    file_name="network_attack_alerts.csv",
    mime="text/csv"
)

# ==========================================
# 11. PROJECT LIMITATIONS
# ==========================================

st.subheader("Project Limitations")

st.warning(
    """
    1. Each data window contains 1,000 CSV rows, not a fixed time interval.

    2. The dataset file order does not establish real-world chronology.

    3. Risk thresholds are exploratory and are not calibrated probabilities.

    4. Random Forest has not outperformed the persistence baseline in this evaluation.

    5. This is an academic research prototype and has not been validated
       for deployment in a real network.
    """
)

# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Network Attack Forecasting Agent | "
    "CICIDS2017 Dataset | Academic Prototype"
)
