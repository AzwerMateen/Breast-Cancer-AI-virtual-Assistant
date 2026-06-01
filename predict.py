from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "breast_cancer_model.h5"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

def predict_mammogram(image_path):
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        image = Image.open(image_path).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        prediction = float(model.predict(image_array, verbose=0)[0][0])

        if prediction >= 0.5:
            result = "Positive"
            confidence = prediction
            image_risk = prediction
            status = "Possible malignant pattern detected"
        else:
            result = "Negative"
            confidence = 1 - prediction
            image_risk = prediction
            status = "No strong malignant pattern detected"

        recommendation = "Consult a qualified doctor for final diagnosis."

        details = {
            "finding": "AI image pattern analysis",
            "location": "Needs radiologist review",
            "size": "Not measured by model",
            "shape": "Not measured by model",
            "margins": "Not measured by model",
            "density": "Not measured by model",
            "birads": "Needs radiologist review"
        }

        return result, status, confidence, image_risk, recommendation, details

    except Exception as e:
        raise Exception(f"Prediction failed: {e}")