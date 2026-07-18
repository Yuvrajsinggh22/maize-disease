"""
Maize Disease Detection – Flask Web Application
================================================
Upload a maize leaf image and get a disease prediction.
"""

import os
import sys
import torch
import torch.nn.functional as F
from flask import Flask, render_template, request, jsonify
from torchvision import transforms
from PIL import Image

# Add parent directory to sys.path to access the src module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.condconvit import CondConViT

app = Flask(__name__)

# ── Configuration ──────────────────────────────────────────
CLASS_NAMES = ["Common Rust", "Gray Leaf Spot", "Healthy", "Northern Leaf Blight"]
IMG_SIZE = 224
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "condconvit", "CondConViT_best.pth")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── Initialize Model ───────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CondConViT(num_classes=len(CLASS_NAMES))
MODEL_LOADED = False

try:
    if os.path.exists(MODEL_PATH):
        # Allow loading weights even if saved with DataParallel or similar
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()
        MODEL_LOADED = True
        print(f"Model successfully loaded from {MODEL_PATH} on {device}")
    else:
        print(f"Warning: Model weights not found at {MODEL_PATH}")
except Exception as e:
    print(f"Failed to load model: {e}")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model is not loaded on the server. Please check server logs."}), 503

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)
            
            prediction = CLASS_NAMES[predicted_idx.item()]
            confidence_score = confidence.item()

        return jsonify({
            "prediction": prediction,
            "confidence": f"{confidence_score:.2%}"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
