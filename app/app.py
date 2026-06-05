"""
Maize Disease Detection – Flask Web Application
================================================
Upload a maize leaf image and get a disease prediction.
"""

import os
import torch
from flask import Flask, render_template, request, jsonify
from torchvision import transforms
from PIL import Image

app = Flask(__name__)

# ── Configuration ──────────────────────────────────────────
CLASS_NAMES = ["Common Rust", "Gray Leaf Spot", "Healthy", "Northern Leaf Blight"]
IMG_SIZE = 224
MODEL_PATH = os.path.join("..", "models", "condconvit", "CondConViT_best.pth")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    image = Image.open(file.stream).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)

    # TODO: load model and run inference
    # model = load_model()
    # with torch.no_grad():
    #     output = model(input_tensor)
    #     pred = output.argmax(dim=1).item()

    return jsonify({"prediction": "Model not loaded yet"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
