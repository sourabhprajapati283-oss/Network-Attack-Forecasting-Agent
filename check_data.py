import pandas as pd

file = "data/raw/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"

df = pd.read_csv(file, nrows=5, low_memory=False)
df.columns = df.columns.str.strip()

print("Possible time-related columns:")

for col in df.columns:
    if any(word in col.lower() for word in ["time", "date", "timestamp"]):
        print(col)

print("\nFirst 5 rows:")
print(df[["Label"]].head())