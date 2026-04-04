import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

# -----------------------------
# Absolute base path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'ecosorter_model.h5')

print("Base Directory:", BASE_DIR)
print("Model Path:", MODEL_PATH)

# -----------------------------
# Load model
# -----------------------------
model = load_model(MODEL_PATH)

# -----------------------------
# Class Labels
# -----------------------------
classes = ['E', 'O', 'R']

class_names = {
    'E': 'E-Waste',
    'O': 'Organic Waste',
    'R': 'Recyclable Waste'
}

def get_suggestion(pred):
    if pred == 'E':
        return "Dispose at certified e-waste centers."
    elif pred == 'O':
        return "Dispose in compost/wet waste bin."
    elif pred == 'R':
        return "Dispose in recyclable/dry waste bin."

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    suggestion = None
    image_path = None

    if request.method == 'POST':
        file = request.files['file']

        if file:
            upload_folder = os.path.join(BASE_DIR, app.config['UPLOAD_FOLDER'])
            os.makedirs(upload_folder, exist_ok=True)

            filepath = os.path.join(upload_folder, file.filename)
            file.save(filepath)

            # For HTML display
            image_path = os.path.join('static', 'uploads', file.filename)

            # Load image
            img = image.load_img(filepath, target_size=(128, 128))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            # Predict
            result = model.predict(img_array)
            predicted_index = np.argmax(result)

            prediction = class_names[classes[predicted_index]]
            confidence = round(np.max(result) * 100, 2)
            suggestion = get_suggestion(classes[predicted_index])

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        suggestion=suggestion,
        image_path=image_path
    )

if __name__ == '__main__':
    app.run(debug=True)