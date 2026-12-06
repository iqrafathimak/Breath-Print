import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/metadata.csv", dtype={"patient_id": str})
X = df.index.values
y = df["abnormal"].values
groups = df["patient_id"].values


gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

train_p = set(df.iloc[train_idx]["patient_id"])
test_p  = set(df.iloc[test_idx]["patient_id"])

print(f"Train patients: {len(train_p)}  Test patients: {len(test_p)}")
print(f"Overlap: {len(train_p & test_p)}")   # MUST be 0

print(f"\nTrain cycles: {len(train_idx)}  Test cycles: {len(test_idx)}")
print(f"Train abnormal rate: {df.iloc[train_idx]['abnormal'].mean():.3f}")
print(f"Test  abnormal rate: {df.iloc[test_idx]['abnormal'].mean():.3f}")


