import sys, platform
print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())

import numpy as np; print("numpy:", np.__version__)
import pandas as pd; print("pandas:", pd.__version__)
import scipy; print("scipy:", scipy.__version__)
import librosa; print("librosa:", librosa.__version__)
import sklearn; print("scikit-learn:", sklearn.__version__)
import torch; print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
import torchaudio; print("torchaudio:", torchaudio.__version__)
import transformers; print("transformers:", transformers.__version__)
import flask; print("flask:", flask.__version__)

sr = 8000
t = np.linspace(0, 1, sr, endpoint=False)
y = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
print("Mel shape:", mel.shape)

x = torch.randn(1, 3); print("Torch matmul:", (x @ x.T).shape)
print("\n✅ Environment ready.")