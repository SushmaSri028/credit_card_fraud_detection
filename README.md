# 💳 Credit Card Fraud Detection API

A machine learning-based system designed to identify fraudulent credit card transactions in real-time. This project features a trained **Random Forest** model deployed as a **Flask REST API**.

## 🚀 Project Overview
This project addresses the challenge of credit card fraud by analyzing transaction patterns. Because fraud cases are extremely rare (imbalanced data), the model is optimized using specific techniques to ensure high detection rates (Recall) while maintaining accuracy.

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Machine Learning:** Scikit-Learn (Random Forest Classifier)
- **Data Analysis:** Pandas, NumPy
- **API Framework:** Flask
- **Model Persistence:** Joblib

## 📁 Project Structure
- `app.py`: The Flask server that serves the prediction endpoint.
- `model.py`: The script used to train the model and save the `.pkl` files.
- `test_api.py`: A script to test the API locally.
- `fraud_model.pkl` & `scaler.pkl`: Pre-trained model and data scaler.

## ⚙️ Setup and Usage

### Prerequisites
Install the required libraries:
```bash
pip install flask pandas scikit-learn joblib requests