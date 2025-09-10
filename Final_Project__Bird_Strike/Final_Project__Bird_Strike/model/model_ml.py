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

# Preprocessing function (similar to what you have in your code)
def preprocess_data(data, scaler):
    df_bird_strike = pd.DataFrame(data, index=[0])  # Create a DataFrame from the input data

    def feature_engineering(df):
        # Buat Features FlightDate dan drop
        df['FlightDate'] = pd.to_datetime(df['FlightDate'], format='%m/%d/%Y', errors='coerce')

        # Extract year, month, day, and day of the week
        df['FlightMonth'] = df['FlightDate'].dt.month
        df['FlightDay'] = df['FlightDate'].dt.day

        df['Date'] = pd.to_datetime(df['FlightDate'])
        df['Month'] = df["Date"].dt.month

        def month_to_season(m):
            if m in [12,1,2]: return "4"
            elif m in [3,4,5]: return "1"
            elif m in [6,7,8]: return "2"
            else: return "3"

        df['Season'] = df['Month'].apply(month_to_season)

        df.drop(['FlightDate', 'Month', 'Date'], axis=1, inplace=True)

        return df

    df_bird_strike = feature_engineering(df_bird_strike)

    def label_encoder(df):
        train=df.copy()
        train.loc[(train['Altitude'] >= 1) & (train['Altitude'] <= 100), 'Altitude'] = 1
        train.loc[(train['Altitude'] >= 100) & (train['Altitude'] <= 500), 'Altitude'] = 2
        train.loc[(train['Altitude'] >= 500) & (train['Altitude'] <= 1000), 'Altitude'] = 3
        train.loc[(train['Altitude'] >= 1000) & (train['Altitude'] <= 5000), 'Altitude'] = 4
        train.loc[(train['Altitude'] >= 5000) & (train['Altitude'] <= 10000), 'Altitude'] = 5
        train.loc[(train['Altitude'] >= 10000) & (train['Altitude'] <= 50000), 'Altitude'] = 6
        train.loc[(train['Altitude'] >= 50000), 'Altitude'] = 7

        train.loc[(train['NumberStruckActual'] >= 1) & (train['NumberStruckActual'] <= 5), 'NumberStruckActual'] = 1
        train.loc[(train['NumberStruckActual'] >= 5) & (train['NumberStruckActual'] <= 10), 'NumberStruckActual'] = 2
        train.loc[(train['NumberStruckActual'] >= 10) & (train['NumberStruckActual'] <= 15), 'NumberStruckActual'] = 3
        train.loc[(train['NumberStruckActual'] >= 15) & (train['NumberStruckActual'] <= 20), 'NumberStruckActual'] = 4
        train.loc[(train['NumberStruckActual'] >= 20) & (train['NumberStruckActual'] <= 25), 'NumberStruckActual'] = 5
        train.loc[(train['NumberStruckActual'] >= 25) & (train['NumberStruckActual'] <= 30), 'NumberStruckActual'] = 6
        train.loc[(train['NumberStruckActual'] >= 30) & (train['NumberStruckActual'] <= 35), 'NumberStruckActual'] = 7
        train.loc[(train['NumberStruckActual'] >= 35) & (train['NumberStruckActual'] <= 50), 'NumberStruckActual'] = 8
        train.loc[(train['NumberStruckActual'] >= 50) & (train['NumberStruckActual'] <= 100), 'NumberStruckActual'] = 9
        train.loc[(train['NumberStruckActual'] >= 100) & (train['NumberStruckActual'] <= 500), 'NumberStruckActual'] = 10
        train.loc[(train['NumberStruckActual'] >= 500), 'NumberStruckActual'] = 11

        categorical_features = train.copy()
        categorical_features['IsAircraftLarge?'] = categorical_features['IsAircraftLarge?'].replace({'Yes':1,'No':0})
        categorical_features['PilotWarned'] = categorical_features['PilotWarned'].replace({'Y':1,'N':0})
        categorical_features['ConditionsSky'] = categorical_features['ConditionsSky'].replace({ 'Overcast' : 2,'Some Cloud':1,'No Cloud':0})
        categorical_features['ConditionsPrecipitation'] = categorical_features['ConditionsPrecipitation'].replace({'Not Reported':0,'Fog' : 1, 'Rain' : 2, 'Snow' : 3, 'Fog, Rain' : 4,'Fog, Snow': 5,
                                                                                                                  'Rain, Snow' : 6, 'Fog, Rain, Snow' :7})
        categorical_features['WildlifeSize'] = categorical_features['WildlifeSize'].replace({'Small' :1, 'Medium' :2, 'Large': 3})
        categorical_features['FlightPhase'] = categorical_features['FlightPhase'].replace({'Parked' : 1, 'Taxi' : 2, 'Take-off run' : 3, 'Descent' : 4, 'Approach' : 5, 'Landing Roll':6,
                                                                                          'Climb':7})
        df = categorical_features.copy()
        return df

    df_bird_strike = label_encoder(df_bird_strike)

    def scaler_data(df, scaler):


        # Fit & transform hanya kolom numerik
        df = scaler.fit_transform(df)

        return df

    df_bird_strike = scaler_data(df_bird_strike, scaler)

    return df_bird_strike

# Prediction function
def predict_label(df, loaded_model):
    predictions = loaded_model.predict(df)
    label_mapping = {
        0: 'No Damage',
        1: 'Damage'
    }
    return label_mapping.get(predictions[0], 'Unknown')