from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from PIL import Image
import json
import  os

# Make TensorFlow optional so the API can run without it
try:
    import tensorflow as tf  # type: ignore
    TENSORFLOW_AVAILABLE = True
except Exception:
    tf = None  # type: ignore
    TENSORFLOW_AVAILABLE = False
app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:3001"],  # Your Flask frontend port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and labels (if available)
model_loaded = False
labels = {i: f"fruit_{i}" for i in range(10)}  # Default mock labels
if TENSORFLOW_AVAILABLE:
    try:
        model = tf.keras.models.load_model('fruit_classifier_model.h5')  # type: ignore
        with open('fruit_labels.json', 'r') as f:
            class_indices = json.load(f)
        labels = {v: k for k, v in class_indices.items()}
        model_loaded = True
    except Exception:
        model_loaded = False

# Calorie database
calorie_db = {
    'apple': 52, 'banana': 89, 'orange': 47, 'strawberry': 32, 'grape': 69,
    'watermelon': 30, 'pineapple': 50, 'mango': 60, 'kiwi': 61, 'pear': 57
}


def predict_image(image):
    """Predict fruit type"""
    try:
        img = Image.open(image).resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        if model_loaded:
            predictions = model.predict(img_array)
            predicted_class = labels[np.argmax(predictions)]
            confidence = np.max(predictions)
        else:
            # Mock prediction
            predicted_class = "apple"
            confidence = 0.85

        return predicted_class, confidence
    except Exception as e:
        return "unknown", 0.0


def analyze_ripeness(image_path, fruit_type):
    """Analyze ripeness based on color"""
    try:
        img = Image.open(image_path)
        img_array = np.array(img)

        if len(img_array.shape) == 3:
            avg_red = np.mean(img_array[:, :, 0])
            avg_green = np.mean(img_array[:, :, 1])
            avg_blue = np.mean(img_array[:, :, 2])

            saturation = (np.max([avg_red, avg_green, avg_blue]) -
                          np.min([avg_red, avg_green, avg_blue])) / 255.0

            if saturation > 0.5:
                return "Ripe"
            elif saturation > 0.3:
                return "Slightly ripe"
            else:
                return "Unripe"
        return "Unknown"
    except:
        return "Unknown"


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Save the uploaded file temporarily
        contents = await file.read()
        with open("temp_image.jpg", "wb") as f:
            f.write(contents)

        # Predict fruit
        fruit_type, confidence = predict_image("temp_image.jpg")

        # Analyze ripeness
        ripeness = analyze_ripeness("temp_image.jpg", fruit_type)

        # Estimate calories
        calories = calorie_db.get(fruit_type, "Unknown")

        return {
            "fruit_type": fruit_type,
            "confidence": float(confidence),
            "ripeness": ripeness,
            "calories": calories
        }

    except Exception as e:
        return {"error": str(e)}

    finally:
        # Clean up temp file
        if os.path.exists("temp_image.jpg"):
            os.remove("temp_image.jpg")


if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)