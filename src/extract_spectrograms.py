import os
import numpy as np
import pandas as pd
import librosa
from scipy.signal import butter, sosfilt
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# Paths
DATA_DIR = r"data/respiratory_sound_database/audio_and_txt_files"
OUT_DIR = r"data/processed_spectrograms"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv("data/metadata.csv", dtype={"patient_id": str})
df["duration"] = df["end"] - df["start"]

# We want exactly 128x64 resolution
TARGET_MELS = 128
TARGET_FRAMES = 64
SR = 8000

def extract_mel(y, sr):
    """Convert audio array to fixed-size 128x64 mel spectrogram (in dB)."""
    # 1. Band-pass filter 150-2000 Hz
    sos = butter(4, [150, 2000], btype="bandpass", fs=sr, output="sos")
    y_filtered = sosfilt(sos, y).astype(np.float32)

    # 2. Generate Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=y_filtered, sr=sr, n_mels=TARGET_MELS, fmax=4000)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # 3. Pad or crop to exactly 64 frames (time steps)
    if mel_db.shape[1] < TARGET_FRAMES:
        pad_width = TARGET_FRAMES - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="constant", constant_values=-80.0)
    else:
        mel_db = mel_db[:, :TARGET_FRAMES]

    return mel_db

print(f"Extracting spectrograms for {len(df)} cycles...")

# Iterate through metadata
for idx, row in tqdm(df.iterrows(), total=len(df)):
    wav_path = os.path.join(DATA_DIR, row["filename"])
    
    try:
        # Load ONLY the annotated cycle
        y, _ = librosa.load(wav_path, sr=SR, offset=row["start"], duration=row["duration"])
        
        # Skip if the loaded audio is too short (e.g., < 0.2s)
        if len(y) < SR * 0.2:
            continue
            
        mel_db = extract_mel(y, SR)
        
        # Save as a NumPy file
        # Name format: patientID_cycleID.npy so we can tie it back to metadata later
        out_name = f"{row['patient_id']}_{idx}.npy"
        out_path = os.path.join(OUT_DIR, out_name)
        np.save(out_path, mel_db)
        
        # Add the new path to the dataframe
        df.at[idx, "spec_path"] = out_path

    except Exception as e:
        print(f"Error on {row['filename']} cycle {row['cycle_id']}: {e}")

# Drop rows that failed to process
df = df.dropna(subset=["spec_path"])

# Save updated metadata
df.to_csv("data/metadata_processed.csv", index=False)
print(f"\nDone! Successfully processed {len(df)} spectrograms.")
print("Saved updated metadata to data/metadata_processed.csv")