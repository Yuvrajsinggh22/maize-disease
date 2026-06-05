# 🌽 Maize Disease Detection

Deep learning pipeline for automated maize (corn) leaf disease classification using a novel **CondConViT** (Conditional Convolutional Vision Transformer) architecture and **C3GAN** (Class-Conditional Contrastive GAN) for synthetic data augmentation.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Web Application](#web-application)
- [License](#license)

---

## 🔍 Overview

This project addresses maize leaf disease detection through:

1. **Baseline Models** – Transfer learning with MobileNetV2, DenseNet121, EfficientNet-B0, and ResNet50
2. **CondConViT** – A hybrid CNN-ViT model combining Conditional Inception modules, CASSE attention, and a Vision Transformer encoder
3. **C3GAN** – Class-conditional GAN for generating synthetic training images to handle class imbalance
4. **Grad-CAM** – Explainability via gradient-weighted class activation maps

### Disease Classes

| Class | Description |
|-------|-------------|
| Common Rust | *Puccinia sorghi* – orange-brown pustules on leaves |
| Gray Leaf Spot | *Cercospora zeae-maydis* – rectangular gray lesions |
| Healthy | No visible disease symptoms |
| Northern Leaf Blight | *Exserohilum turcicum* – large cigar-shaped lesions |

---

## 📁 Dataset

Images are organized in `dataset/processed/` with train/val/test splits:

```
dataset/processed/
├── train/       # Training images
├── val/         # Validation images
└── test/        # Test images
```

Each split contains subdirectories for each disease class.

---

## 🏗️ Architecture

### CondConViT

The CondConViT architecture combines:
- **Conditional Inception** modules for multi-scale feature extraction
- **CASSE** (Channel & Spatial Squeeze-Excitation) attention
- **Vision Transformer** encoder for global context modeling

### C3GAN

Class-conditional GAN for synthetic data generation:
- **Generator** – Produces realistic maize leaf images conditioned on disease class
- **Discriminator** – Classifies real vs. synthetic with class-conditional projection

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/Yuvrajsinggh22/maize-disease.git
cd maize-disease

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Data Preprocessing
```bash
python -m src.preprocessing
```

### Train Baseline Models
```bash
# See notebooks/02_baseline_models.ipynb for guided training
```

### Train CondConViT
```bash
python -m src.train_condconvit --epochs 50 --lr 1e-4 --batch_size 32
```

### Train C3GAN
```bash
python -m src.c3gan.train_c3gan --epochs 200 --latent_dim 128
```

### Evaluate Models
```bash
# See notebooks/05_evaluation.ipynb for comprehensive evaluation
```

### Generate Grad-CAM Visualizations
```bash
# See notebooks/06_gradcam.ipynb for explainability analysis
```

---

## 📊 Results

Results including confusion matrices, classification reports, and training curves are saved in the `results/` directory.

---

## 🌐 Web Application

```bash
cd app
python app.py
```

Open `http://localhost:5000` in your browser to upload maize leaf images for prediction.

---

## 📄 License

This project is for academic and research purposes.
