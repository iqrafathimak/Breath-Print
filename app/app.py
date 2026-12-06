import torch
import torch.nn as nn
import numpy as np
import librosa
import gradio as gr
from torchvision.models import vit_b_16
import torchvision.transforms as transforms
from scipy.signal import butter, sosfilt
import os

# Try to import spaces for Hugging Face ZeroGPU
try:
    import spaces
    HAS_SPACES = True
except ImportError:
    HAS_SPACES = False

# 1. Set device (Will use CPU if no GPU, which is perfectly fine for the demo)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")

# 2. Load the Model
model_path = "breathprint_vit_model.pth"
if not os.path.exists(model_path):
    print(f"Error: Model not found at {model_path}")
    
model = vit_b_16()
model.heads.head = nn.Linear(model.heads.head.in_features, 2)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# 3. Audio Processing Pipeline
# Apply @spaces.GPU only if we are on Hugging Face
if HAS_SPACES:
    @spaces.GPU
    def process_audio(audio_path):
        return _process_audio_logic(audio_path)
else:
    def process_audio(audio_path):
        return _process_audio_logic(audio_path)

def _process_audio_logic(audio_path):
    if audio_path is None:
        return "Please upload a .wav or .mp3 file."
        
    # Load audio to 8kHz (using kaiser_fast for robust mp3 decoding)
    y, sr = librosa.load(audio_path, sr=8000, res_type='kaiser_fast')
    
    # Band-pass filter 150-2000 Hz
    sos = butter(4, [150, 2000], btype="bandpass", fs=sr, output="sos")
    y = sosfilt(sos, y).astype(np.float32)
    
    # Generate Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=4000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Pad to 128 frames
    if mel_db.shape[1] < 128:
        mel_db = np.pad(mel_db, ((0, 0), (0, 128 - mel_db.shape[1])), mode="constant", constant_values=-80.0)
    else:
        mel_db = mel_db[:, :128]
        
    # Normalize and make 3 channels
    mel_db = (mel_db + 80) / 80
    mel_3d = np.stack([mel_db, mel_db, mel_db], axis=0)
    
    # Convert to tensor and resize to 224x224
    tensor_img = torch.tensor(mel_3d, dtype=torch.float32)
    resize = transforms.Resize((224, 224))
    tensor_img = resize(tensor_img).unsqueeze(0).to(device) 
    
    # Model Inference
    with torch.no_grad():
        logits = model(tensor_img)
        probs = torch.nn.functional.softmax(logits, dim=1)[0]
        
    normal_prob = probs[0].item()
    abnormal_prob = probs[1].item()
    
    # Threshold set to 0.50 (change if you found a better threshold)
    threshold = 0.50
    
    if abnormal_prob > threshold:
        result = f"🚨 ABNORMAL (COPD/Risk Detected)\nConfidence: {abnormal_prob*100:.1f}%"
        recommendation = "Please consult a healthcare professional for confirmatory spirometry."
    else:
        result = f"✅ NORMAL\nConfidence: {normal_prob*100:.1f}%"
        recommendation = "Lungs sound clear. Maintain regular checkups."
        
    return f"{result}\n\n{recommendation}"

# 4. Gradio Interface
interface = gr.Interface(
    fn=process_audio,
    inputs=gr.Audio(sources=["upload"], type="filepath", label="Upload a 5-10 second breath audio file"),
    outputs=gr.Textbox(label="Screening Result", lines=4),
    title="🫁 Breath-Print",
    description="Smartphone-based respiratory screening tool (Patient-Aware ViT)",
)

if __name__ == "__main__":
    interface.launch(share=False)