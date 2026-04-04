import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# -----------------------------
# 1. Load Model
# -----------------------------
model = load_model("model/ecosorter_model.h5")

# -----------------------------
# 2. Class Labels
# -----------------------------
classes = ['E', 'O', 'R']

# -----------------------------
# 3. Waste Meaning Mapping
# -----------------------------
class_names = {
    'E': 'E-Waste',
    'O': 'Organic Waste',
    'R': 'Recyclable Waste'
}

# -----------------------------
# 4. Disposal Suggestions
# -----------------------------
def get_suggestion(pred):
    if pred == 'E':
        return "Dispose at certified e-waste collection centers."
    elif pred == 'O':
        return "Dispose in wet waste or compost bin."
    elif pred == 'R':
        return "Dispose in dry/recyclable waste bin."

# -----------------------------
# 5. Take Image Input
# -----------------------------
img_path = input("Enter image path: ")

if not os.path.exists(img_path):
    print("Invalid path!")
    exit()

# -----------------------------
# 6. Preprocess Image
# -----------------------------
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# -----------------------------
# 7. Prediction
# -----------------------------
prediction = model.predict(img_array)

predicted_index = np.argmax(prediction)
predicted_class = classes[predicted_index]
confidence = np.max(prediction) * 100

# -----------------------------
# 8. Output
# -----------------------------
print("\n===== RESULT =====")
print(f"Predicted Class: {class_names[predicted_class]}")
print(f"Confidence: {confidence:.2f}%")
print(f"Suggestion: {get_suggestion(predicted_class)}")