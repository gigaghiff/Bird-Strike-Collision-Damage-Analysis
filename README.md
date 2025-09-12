# 🦅 Bird Strike – Aircraft Collision Damage Prediction

## 📌 Overview

Bird strike (tabrakan burung dengan pesawat) bisa menyebabkan kerusakan serius, biaya perbaikan tinggi, bahkan potensi kecelakaan. Project ini menggunakan Machine Learning untuk memprediksi apakah bird strike akan menyebabkan **damage** atau tidak.

## 📊 Dataset

* Historical bird strike dataset (tabular)
* Target: `Damage` (Damage vs No Damage)
* Challenge: **imbalanced data** (damage cases jauh lebih sedikit)

## 🎯 Objectives

* Build ML classification model with accuracy >90%
* Identify key features influencing damage
* Simple deployment with ML + Computer Vision prototype

## ⚙️ Methods

* Data Cleaning & Feature Engineering
* Handling Imbalance: **SMOTE / ADASYN**
* Feature Selection: Chi-Square, Random Forest Importance, L1 Lasso
* Models: Linear Regression, Random Forest, XGBoost (+ Hyperparameter Tuning & AdaBoost)

## 📈 Results

* Best Model: **XGBoost + SMOTE**
* Accuracy ≈ 90% | AUC ≈ 0.80
* Top Features: `FlightPhase`, `Altitude`, `Engines`, `WildlifeSize`, `IsAircraftLarge`

## 💡 Key Insights

* Risk of damage is higher in **approach & landing phase**
* More common in small–medium aircraft during clear weather
* Insights support risk management & cost reduction for airlines

## 🚀 Future Work

* Computer Vision: detect bird species & flight direction
* Regression model: estimate financial loss from damage
* Real-time system: integrate with airport radar/cameras

---

👤 **Author**: Muhammad Zhillan Ghiffari
