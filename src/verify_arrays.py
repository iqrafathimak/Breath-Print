import numpy as np
import pandas as pd

df = pd.read_csv("data/metadata_processed.csv", dtype={"patient_id": str})
print(f"Total processed rows: {len(df)}")

# Pick a random sample
sample_path = df.iloc[0]["spec_path"]
arr = np.load(sample_path)

print(f"Sample array shape: {arr.shape}  (must be 128, 64)")
print(f"Data type: {arr.dtype}")
print(f"Min value: {arr.min():.2f}, Max value: {arr.max():.2f}  (usually between -80 and 0)")