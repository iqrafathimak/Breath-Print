"""
Parse ICBHI 2017:
- Extract patient ID from filenames
- Read cycle annotations (.txt)
- Merge with patient_diagnosis.csv
- Output a single DataFrame: metadata.csv
"""

import os
import re
import pandas as pd

DATA_DIR = r"data/Respiratory_Sound_Database"
AUDIO_DIR = os.path.join(DATA_DIR, "audio_and_txt_files")
DIAG_CSV  = os.path.join(DATA_DIR, "patient_diagnosis.csv")
OUT_CSV   = os.path.join("data", "metadata.csv")

def parse_filename(fname: str):
    """101_1b1_Al_sc_Meditron.wav -> dict"""
    base = os.path.splitext(fname)[0]
    parts = base.split("_")
    return {
        "filename": fname,
        "patient_id": parts[0],
        "recording_idx": parts[1] if len(parts) > 1 else None,
        "chest_loc": parts[2] if len(parts) > 2 else None,
        "acq_mode": parts[3] if len(parts) > 3 else None,
        "device": parts[4] if len(parts) > 4 else None,
    }

def parse_annotation(txt_path: str):
    """Read one .txt -> list of cycles: (start, end, crackle, wheeze)"""
    cycles = []
    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"\s+", line)
            if len(parts) < 4:
                continue
            start, end, crackle, wheeze = parts[:4]
            cycles.append({
                "start": float(start),
                "end": float(end),
                "crackle": int(crackle),
                "wheeze": int(wheeze),
            })
    return cycles

def main():
    # 1) patient diagnosis
    diag = pd.read_csv(DIAG_CSV, header=None, names=["patient_id", "diagnosis"])
    diag["patient_id"] = diag["patient_id"].astype(str).str.strip()
    diag["diagnosis"] = diag["diagnosis"].astype(str).str.strip()
    print(f"Diagnosis rows: {len(diag)}  unique patients: {diag['patient_id'].nunique()}")
    print("Diagnosis distribution:\n", diag["diagnosis"].value_counts())

    # 2) walk wavs + txts
    records = []
    wav_files = sorted(f for f in os.listdir(AUDIO_DIR) if f.endswith(".wav"))
    print(f"\nFound {len(wav_files)} wav files")

    for wav in wav_files:
        meta = parse_filename(wav)
        txt = wav.replace(".wav", ".txt")
        txt_path = os.path.join(AUDIO_DIR, txt)
        if not os.path.exists(txt_path):
            print(f"  [warn] missing annotation: {txt}")
            continue
        cycles = parse_annotation(txt_path)
        for i, c in enumerate(cycles):
            records.append({
                **meta,
                "cycle_id": i,
                "start": c["start"],
                "end": c["end"],
                "crackle": c["crackle"],
                "wheeze": c["wheeze"],
                "abnormal": int(c["crackle"] == 1 or c["wheeze"] == 1),
            })

    df = pd.DataFrame(records)
    print(f"\nTotal annotated cycles: {len(df)}")

    # 3) merge diagnosis
    df = df.merge(diag, on="patient_id", how="left")
    missing = df["diagnosis"].isna().sum()
    if missing:
        print(f"[warn] {missing} cycles without diagnosis")

    # 4) summary
    print("\nCycles per class (abnormal):")
    print(df["abnormal"].value_counts())
    print("\nUnique patients in metadata:", df["patient_id"].nunique())
    print("\nCycles per diagnosis:")
    print(df.groupby("diagnosis")["cycle_id"].count().sort_values(ascending=False))

    # 5) save
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved -> {OUT_CSV}  (shape={df.shape})")

if __name__ == "__main__":
    main()