import os
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
from werkzeug.utils import secure_filename

# --------------------
# Configuration
# --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, '..', 'frontend')
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, 'saved_model', 'waste_classifier.h5')
ALTERNATE_MODEL_PATH = os.path.join(BASE_DIR, '..', 'backend', 'saved_model', 'waste_classifier.h5')
# Resolve model path (use env var if provided)
MODEL_PATH = os.environ.get('WASTE_MODEL_PATH', DEFAULT_MODEL_PATH)
if not os.path.exists(MODEL_PATH) and os.path.exists(ALTERNATE_MODEL_PATH):
    MODEL_PATH = ALTERNATE_MODEL_PATH

IMAGE_SIZE = (224, 224)
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Class names must match training order
WASTE_CLASSES = ['Biodegradable', 'E-Waste', 'Non-Biodegradable']

# --------------------
# Flask app setup
# --------------------
app = Flask(
    __name__,
    static_folder=os.path.join(FRONTEND_DIR),
    template_folder=os.path.join(FRONTEND_DIR)
)
CORS(app)

# --------------------
# Model loader & utils
# --------------------
model = None

def load_ml_model():
    """Loads the trained Keras model into memory."""
    global model
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
        model = load_model(MODEL_PATH, compile=False)
        print(f"✅ Model loaded successfully from: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Could not load model: {e}")
        model = None

def preprocess_image(image_file):
    """Convert uploaded file stream into model-ready array."""
    img = Image.open(image_file).convert('RGB')
    img = img.resize(IMAGE_SIZE)
    img_array = np.array(img).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # shape (1, H, W, C)
    return img_array

# --------------------
# Routes: frontend + static
# --------------------
@app.route('/')
def home():
    """Serve frontend index.html"""
    try:
        return render_template('index.html')
    except Exception:
        # fallback: send static index file
        return send_from_directory(FRONTEND_DIR, 'index.html')

@app.route('/<path:path>')
def send_static_files(path):
    """Serve static frontend assets (css, js, images)."""
    return send_from_directory(FRONTEND_DIR, path)

# --------------------
# API: prediction
# --------------------
@app.route('/api/segregate', methods=['POST'])
def segregate_waste():
    """Receives image, predicts class, returns probabilities for all classes."""
    if model is None:
        return jsonify({"message": "Model not loaded. Server issue."}), 503

    if 'file' not in request.files:
        return jsonify({"message": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"message": "No file selected"}), 400

    try:
        # Secure filename and save (optional)
        filename = secure_filename(file.filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        # Reset stream pointer (in case save moved it)
        try:
            file.stream.seek(0)
        except Exception:
            pass

        # Preprocess and predict
        image_array = preprocess_image(file.stream)
        raw_preds = model.predict(image_array)  # shape (1, N)
        raw_vector = np.array(raw_preds[0], dtype=float)

        # Softmax guard: ensure probabilities sum to ~1
        if not np.isclose(raw_vector.sum(), 1.0, atol=1e-3):
            probs = tf.nn.softmax(raw_vector).numpy()
        else:
            probs = raw_vector

        # Build class probability list with percentages
        class_probs = []
        for cls, p in zip(WASTE_CLASSES, probs):
            pct = round(float(p) * 100.0, 2)
            class_probs.append({
                "class": cls,
                "probability": float(p),
                "percentage": pct
            })

        predicted_index = int(np.argmax(probs))
        category = WASTE_CLASSES[predicted_index]
        confidence = float(probs[predicted_index])

        print(f"Prediction: {category} ({confidence:.4f}) - vector: {probs.tolist()}")

        return jsonify({
            "category": category,
            "confidence": confidence,
            "class_probs": class_probs
        })

    except Exception as e:
        print(f"🚨 Processing Error: {e}", flush=True)
        return jsonify({"message": f"Internal server error: {e}"}), 500

# --------------------
# Run server
# --------------------
if __name__ == '__main__':
    load_ml_model()
    # Helpful info
    print(f"Frontend served from: {FRONTEND_DIR}")
    print(f"Upload folder: {UPLOAD_FOLDER}")
    app.run(host='127.0.0.1', port=5000, debug=True)
