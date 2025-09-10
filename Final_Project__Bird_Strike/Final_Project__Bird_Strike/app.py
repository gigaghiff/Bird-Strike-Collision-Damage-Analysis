import pandas as pd
import numpy as np
import joblib
import sklearn
import random
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from flask import Flask, request, jsonify, render_template
import warnings
warnings.filterwarnings('ignore')
from PIL import Image
import cv2
import xgboost as xgb
from model.model_cv import cv_prediction
from model.model_ml import preprocess_data, predict_label

app = Flask(__name__)

# Load model dan scaler
loaded_model = joblib.load('xgb_smote.pkl')
scaler = joblib.load('StandardScaler.pkl')

# Halaman utama
@app.route('/')
def index():
    return render_template('index.html')

# Endpoint prediksi
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil file gambar
        file1 = request.files.get('image1')
        file2 = request.files.get('image2')

        image1, image2 = None, None
        if file1:
            image1 = cv2.imdecode(np.frombuffer(file1.read(), np.uint8), cv2.IMREAD_COLOR)
        if file2:
            image2 = cv2.imdecode(np.frombuffer(file2.read(), np.uint8), cv2.IMREAD_COLOR)

        # Jalankan CV model
        CV_NumberStruckActual, CV_WildlifeSize = cv_prediction(image1, image2) if (image1 is not None and image2 is not None) else (0, "Medium")

        # Ambil input form lainnya
        data = {
            'Engines': request.form.get('Engines', type=float),
            'FlightPhase': request.form.get('FlightPhase'),
            'WildlifeSize': CV_WildlifeSize,
            'PilotWarned': request.form.get('PilotWarned'),
            'ConditionsSky': request.form.get('ConditionsSky'),
            'ConditionsPrecipitation': request.form.get('ConditionsPrecipitation'),
            'IsAircraftLarge?': request.form.get('IsAircraftLarge'),
            'FlightDate': request.form.get('FlightDate'),
            'Altitude': request.form.get('Altitude', type=float),
            'NumberStruckActual': CV_NumberStruckActual
        }

        # Preprocessing + prediksi
        processed_data = preprocess_data(data, scaler)
        prediction = predict_label(processed_data, loaded_model)

        return render_template('index.html', prediction=prediction)

    except Exception as e:
        return render_template('index.html', prediction=f"❌ Error: {str(e)}")


if __name__ == '__main__':
    app.run(debug=True)  # Run the Flask app in debug mode