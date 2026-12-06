import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/metadata.csv", dtype={"patient_id": str})

print(f"Total cycles: {len(df)}")
print(f"Total patients: {df['patient_id'].nunique()}\n")

# 1. Class distribution (Normal vs Abnormal)
print("Abnormal distribution:")
print(df["abnormal"].value_counts(normalize=True).round(3))
print()

# 2. Disease distribution
print("Cycles per diagnosis:")
print(df.groupby("diagnosis")["cycle_id"].count().sort_values(ascending=False))
print()

# 3. Cycle duration stats (end - start)
df["duration"] = df["end"] - df["start"]
print("Cycle duration (seconds):")
print(df["duration"].describe().round(3))

# Plot class balance
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="abnormal")
plt.title("Class Distribution (0=Normal, 1=Abnormal)")
plt.savefig("results/class_distribution.png", dpi=150)
plt.show()

# Plot cycle durations
plt.figure(figsize=(8, 4))
sns.histplot(df["duration"], bins=50, kde=True)
plt.title("Respiratory Cycle Duration (seconds)")
plt.xlabel("Duration (s)")
plt.savefig("results/cycle_duration.png", dpi=150)
plt.show()