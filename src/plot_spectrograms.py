import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

DATA_DIR = r"data/respiratory_sound_database/audio_and_txt_files"
df = pd.read_csv("data/metadata.csv", dtype={"patient_id": str})
df["duration"] = df["end"] - df["start"]
# Pick 3 normal and 3 abnormal cycles
normal = df[df["abnormal"] == 0].sample(3, random_state=42)
abnormal = df[df["abnormal"] == 1].sample(3, random_state=42)
samples = pd.concat([normal, abnormal])

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, (_, row) in enumerate(samples.iterrows()):
    wav_path = os.path.join(DATA_DIR, row["filename"])
    
    # 1. Load only the annotated cycle
    y, sr = librosa.load(wav_path, sr=8000, offset=row["start"], duration=row["duration"])
    
    # 2. Band-pass filter 150-2000 Hz
    from scipy.signal import butter, sosfilt
    sos = butter(4, [150, 2000], btype="bandpass", fs=sr, output="sos")
    y = sosfilt(sos, y).astype(np.float32)

    # 3. Mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=4000)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # 4. Plot
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=axes[i])
    label = "ABNORMAL" if row["abnormal"] == 1 else "NORMAL"
    axes[i].set_title(f"{label} | {row['diagnosis']} | pid {row['patient_id']}")

plt.tight_layout()
plt.savefig("results/sample_spectrograms.png", dpi=150)
plt.show()