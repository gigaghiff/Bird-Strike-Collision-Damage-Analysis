import pandas as pd
import numpy as np
import joblib
import sklearn
import random
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from flask import Flask, request, jsonify
import warnings
warnings.filterwarnings('ignore')
import xgboost as xgb
from PIL import Image
import cv2

def cv_prediction(image1, image2):

    def image_sizing(image):
        height, width, channels = image.shape
        total_pixels = height * width
        return width

    width = image_sizing(image1)
    width

    def first_camera(image):

        # === 2. Convert to grayscale ===
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # === 3. Apply adaptive thresholding to better isolate objects ===
        # This might need tuning based on the image
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 11, 2) # Example values, might need adjustment

        # === 4. Find contours (potential objects) ===
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        print("Jumlah objek terdeteksi:", len(contours))

        # === 5. Loop through objects and measure length ===
        bird_count1 = 0
        for i, cnt in enumerate(contours):
            # Filter contours based on size or shape if necessary to isolate birds
            area = cv2.contourArea(cnt)
            # Example: Filter out very small or very large contours
            if 50 < area < 5000: # These values are examples and will likely need tuning
                bird_count1 += 1
                # Get bounding box
                x, y, w, h = cv2.boundingRect(cnt)


                panjang1 = max(w, h)
                print(f"Objek burung {bird_count1}: panjang kamera 1≈ {panjang1} pixel")


                cv2.rectangle(image, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(image, f"{panjang1}px", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        return bird_count1, panjang1

    bird_count1, panjang1 = first_camera(image1)

    def second_camera(image):

        # === 2. Convert to grayscale ===
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # === 3. Apply adaptive thresholding to better isolate objects ===
        # This might need tuning based on the image
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 11, 2) # Example values, might need adjustment

        # === 4. Find contours (potential objects) ===
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        print("Jumlah objek terdeteksi:", len(contours))

        # === 5. Loop through objects and measure length ===
        bird_count2 = 0
        for i, cnt in enumerate(contours):
            # Filter contours based on size or shape if necessary to isolate birds
            area = cv2.contourArea(cnt)
            # Example: Filter out very small or very large contours
            if 50 < area < 5000: # These values are examples and will likely need tuning
                bird_count2 += 1
                # Get bounding box
                x, y, w, h = cv2.boundingRect(cnt)

                # Length = longest side of bounding box
                panjang2 = max(w, h)
                print(f"Objek burung {bird_count2}: panjang kamera 2 ≈ {panjang2} pixel")

                # Draw bounding box + label length
                cv2.rectangle(image, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(image, f"{panjang2}px", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        print(f"\nTotal burung terdeteksi: {bird_count2}")

        return bird_count2, panjang2

    bird_count2, panjang2 = second_camera(image2)

    def cv_calculation(bird_count1, bird_count2, panjang1, panjang2, width):

        #FieldOfView
        fov = 1

        #pix/deg
        import math
        pixlen = fov/width

        len1 = (panjang1*pixlen)
        len2 = (panjang2*pixlen)

        lenobj = 5/((1/math.tan(len2))-(1/math.tan(len1)))

        if lenobj <2:
          lenobj = 'Low'
        elif lenobj <10 :
          lenobj = 'Medium'
        else : lenobj = 'High'

        if bird_count1 > bird_count2:
          bird_count = bird_count1
        else : bird_count = bird_count2

        print(f'Ukuran objek sebesar: {lenobj}')
        print(f'Jumlah objek sebanyak: {bird_count}')

        return bird_count, lenobj

    CV_NumberStruckActual, CV_WildlifeSize = cv_calculation(bird_count1, bird_count2, panjang1, panjang2, width)

    return CV_NumberStruckActual, CV_WildlifeSize