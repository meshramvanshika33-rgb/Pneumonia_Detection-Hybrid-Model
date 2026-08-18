PNEUMONIA DETECTION USING HYBRID DEEP LEARNING MODEL

PROJECT DESCRIPTION:

- This project detects pneumonia from chest X-ray images using a hybrid deep learning model combining DenseNet121 and ResNet50.

- The final model is integrated with a Flask web application that allows users to upload an X-ray image and receive a NORMAL or PNEUMONIA prediction with a confidence score.

- The application is deployed using Render.

DATASET:

- The project uses the Paul Mooney Chest X-Ray Images (Pneumonia) dataset from Kaggle.

The dataset contains two classes:

- NORMAL
- PNEUMONIA

- Images are resized to 224 × 224 pixels and normalized by dividing pixel values by 255.

MODEL:

The project includes:

- DenseNet121
- ResNet50
- Hybrid DenseNet121 + ResNet50

- The hybrid model combines features extracted from both networks and performs binary classification using a sigmoid output layer.

PERFORMANCE:

- The final hybrid model achieved a reported test accuracy of approximately 91.03%.

WEB APPLICATION:

The application is built using:

- Python
- Flask
- TensorFlow Lite
- HTML/CSS

-The deployed application uses "final_hybrid_model.tflite" for prediction.

DEPLOYMENT:

VS Code → Git → GitHub → Render → Live Web Application

LIVE DEMO:
https://pneumonia-detection-hybrid-model.onrender.com

PROJECT STRUCTURE:

- app.py
- final_hybrid_model.keras
- final_hybrid_model.tflite
- pneumonia_detection.ipynb
- requirements.txt
- templates/
- static/

LIMITATION:

- The model may make incorrect predictions for some difficult X-ray images.
- This project is intended for educational and demonstration purposes and is not a replacement for professional medical diagnosis.

FUTURE SCOPE:

- Compare additional deep learning architectures.
- Add explainable AI techniques such as Grad-CAM.
