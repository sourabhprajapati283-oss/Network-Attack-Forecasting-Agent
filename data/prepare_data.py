
import pandas as pd
from pathlib import Path

raw_folder = Path("data/raw")
output = Path("data/processed/attack_counts.csv")
output.parent.mkdir(parents=True, exist_ok=True)

csv_files = sorted(raw_folder.glob("*.csv"))
all_counts = []

print("Reading all CICIDS2017 CSV files...")

for file in csv_files:
    print("Processing:", file.name)

    df = pd.read_csv(file, low_memory=False)
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        print("Skipping file without Label column:", file.name)
        continue

    labels = df["Label"].astype(str).str.strip()
    is_attack = (labels.str.upper() != "BENIGN").astype(int)

    # Group records into blocks of 1,000 rows
    for start in range(0, len(df), 1000):
        counts = is_attack.iloc[start:start + 1000]
        all_counts.append({
            "window_id": len(all_counts) + 1,
            "source_file": file.name,
            "total_flows": len(counts),
            "attack_count": int(counts.sum())
        })

result = pd.DataFrame(all_counts)
result.to_csv(output, index=False)

print("\nDataset prepared successfully!")
print("Files processed:", len(csv_files))
print("Total windows:", len(result))
print("Total attack records:", int(result["attack_count"].sum()))
print("Windows containing attacks:", int((result["attack_count"] > 0).sum()))
print("Saved to:", output)
print(result.head())
