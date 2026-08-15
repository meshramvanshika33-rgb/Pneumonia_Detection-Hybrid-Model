from flask import Flask, render_template, request
import os
import numpy as np

from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.preprocessing import image


# ==========================================
# FLASK APP
# ==========================================

app = Flask(__name__)


# ==========================================
# LOAD TFLITE MODEL
# ==========================================

MODEL_PATH = "final_hybrid_model.tflite"

interpreter = tf.lite.Interpreter(
    model_path=MODEL_PATH
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("TFLite Hybrid Model Loaded Successfully!")


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    # Check uploaded file
    if "file" not in request.files:
        return "No file uploaded."

    file = request.files["file"]

    # Check filename
    if file.filename == "":
        return "No file selected."

    # Secure filename
    filename = secure_filename(file.filename)


    # ==========================================
    # SAVE UPLOADED IMAGE
    # ==========================================

    upload_folder = os.path.join(
        "static",
        "uploads"
    )

    os.makedirs(
        upload_folder,
        exist_ok=True
    )

    image_path = os.path.join(
        upload_folder,
        filename
    )

    file.save(image_path)


    # ==========================================
    # IMAGE PREPROCESSING
    # SAME AS TRAINING/TESTING
    # ==========================================

    img = image.load_img(
        image_path,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)

    # Add batch dimension
    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # Same preprocessing used during training
    img_array = img_array / 255.0

    # Convert to float32
    img_array = img_array.astype(np.float32)


    # ==========================================
    # TFLITE PREDICTION
    # ==========================================

    interpreter.set_tensor(
        input_details[0]["index"],
        img_array
    )

    interpreter.invoke()

    prediction = interpreter.get_tensor(
        output_details[0]["index"]
    )

    score = float(
        prediction[0][0]
    )


    # ==========================================
    # CLASS MAPPING
    #
    # NORMAL = 0
    # PNEUMONIA = 1
    # ==========================================

    if score >= 0.5:

        result = "PNEUMONIA"
        confidence = score * 100

    else:

        result = "NORMAL"
        confidence = (1 - score) * 100


    # ==========================================
    # TERMINAL OUTPUT
    # ==========================================

    print("--------------------------------")
    print("Prediction Score:", score)
    print("Prediction:", result)
    print("Confidence:", round(confidence, 2), "%")
    print("--------------------------------")


    # ==========================================
    # RESULT PAGE
    # ==========================================

    return render_template(
        "result.html",
        result=result,
        confidence=round(confidence, 2),
        image_path="uploads/" + filename
    )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)