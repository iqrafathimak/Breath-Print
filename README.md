# 🫁 Breath-Print

Breath-Print is a smartphone-based respiratory screening tool that uses AI to detect abnormal breath sounds (COPD/Asthma) using a Vision Transformer (ViT).

## 🚀 Live Demo
Try the live web app here: [https://huggingface.co/spaces/iqraafathima/Breath-Print](https://huggingface.co/spaces/iqraafathima/Breath-Print)

## 🧠 Model Weights
The trained model (`breathprint_vit_model.pth`) is too large for GitHub. 
You can download it from Hugging Face: (https://huggingface.co/spaces/iqraafathima/Breath-Print/tree/main)

## 📊 Dataset
We used the ICBHI 2017 benchmark dataset. To prevent data leakage, we implemented a strict patient-aware split (0% patient overlap between train/test).

## 🛠️ Tech Stack
- **Deep Learning:** PyTorch, Vision Transformer (ViT-B/16)
- **Audio Processing:** Librosa, SciPy
- **Deployment:** Gradio, Hugging Face Spaces

## 📈 Results
- **Sensitivity:** 70.9%
- **Specificity:** 69.1%
- **ICBHI Score:** 0.620
