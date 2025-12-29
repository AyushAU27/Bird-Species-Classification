# app.py
import io
import os
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_from_directory
import tensorflow as tf

# local utils
from utils.preprocessor import preprocess_image, TARGET_SIZE
# Optional: if you keep classes.txt in model/
CLASSES_PATH = os.path.join("model", "classes.txt")
MODEL_PATH = os.path.join("model", "best_cnn_model.keras")

app = Flask(__name__, static_folder="static", template_folder="templates")

# ---- Load model and classes once on startup ----
print("Loading model from:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)
model.summary()  # optional; remove if you don't want console clutter

# load class names if present
if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = [line.strip() for line in f.readlines() if line.strip()]
    print(f"Loaded {len(CLASS_NAMES)} class names from {CLASSES_PATH}")
else:
    CLASS_NAMES = None
    print("No classes.txt found — server will return numeric class indices. To get names, create model/classes.txt with one name per line.")

# ---- Routes ----
@app.route("/")
def index():
    # Renders templates/index.html (your frontend)
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects multipart/form-data with key 'image'.
    Returns JSON: { label: str, accuracy: float, top: [{label, confidence}, ...] }
    """
    if "image" not in request.files:
        return jsonify({"error": "no image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "empty filename"}), 400

    try:
        img_bytes = file.read()
        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": "could not read image", "details": str(e)}), 400

    # Preprocess image to model input
    x = preprocess_image(pil)  # returns shaped numpy array (1, H, W, C)
    # run prediction
    preds = model.predict(x)  # shape (1, N) or (1,) depending on model
    preds = np.asarray(preds).squeeze()

    # If model outputs a single value (binary/logit), convert to probabilities
    if preds.ndim == 0:
        # single scalar
        prob = float(preds)
        topk = [{"label": "class_1", "confidence": prob}]
        best_idx = 0
    else:
        # If logits, convert to softmax
        if preds.max() > 1.0001 or preds.min() < -0.0001:
            # assume logits -> softmax
            preds = tf.nn.softmax(preds).numpy()
        # top-k
        top_k = min(5, preds.shape[-1])
        top_idx = preds.argsort()[-top_k:][::-1]
        topk = []
        for idx in top_idx:
            name = CLASS_NAMES[idx] if CLASS_NAMES and idx < len(CLASS_NAMES) else f"class_{idx}"
            topk.append({"label": name, "confidence": float(preds[idx])})
        best_idx = top_idx[0]
        prob = float(preds[best_idx])

    label_name = CLASS_NAMES[best_idx] if (CLASS_NAMES and best_idx < len(CLASS_NAMES)) else f"class_{best_idx}"

    return jsonify({
        "label": label_name,
        "accuracy": prob,
        "top": topk
    })

# Optional: serve static files if you want a static folder
@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)

if __name__ == "__main__":
    # When running locally, set debug True (remove in production)
    app.run(host="0.0.0.0", port=5000, debug=True)
