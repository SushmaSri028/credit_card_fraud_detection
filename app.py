from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the trained model and scaler
try:
    model = joblib.load('fraud_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("Model and Scaler loaded successfully.")
except FileNotFoundError:
    print("Error: fraud_model.pkl or scaler.pkl not found. Run model.py first.")
    exit()
except Exception as e:
    print(f"An error occurred while loading the model: {e}")
    exit()


# --- 1. Root Route (For Browser Status Check) ---
@app.route('/', methods=['GET'])
def home():
    """Simple status check route to avoid 404 error when navigating to the root URL."""
    return "Fraud Detection API is running. Send a POST request with JSON data to the /predict endpoint."


# --- 2. Prediction Route (The Main API Endpoint) ---
@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts a JSON payload containing transaction features and returns
    a fraud prediction (0 for non-fraud, 1 for fraud).
    """
    try:
        # Get JSON data from the request
        json_ = request.json
        if not json_:
            return jsonify({'error': 'No JSON data provided'}), 400

        # Convert JSON to a single-row DataFrame
        df = pd.DataFrame(json_)

        # 1. Preprocess 'Amount'
        # Check if 'Amount' column exists before scaling and drop it later
        if 'Amount' in df.columns:
            # We must use the saved scaler
            df['NormalizedAmount'] = scaler.transform(df['Amount'].values.reshape(-1, 1))
        else:
            # If Amount is missing, we must ensure NormalizedAmount is created or handle it
            # For this dataset, 'Amount' is critical. We'll raise an error if missing.
            raise ValueError("Required feature 'Amount' not found in input data.")
        
        # 2. Drop the original features that are not used by the model
        # Use errors='ignore' to handle cases where 'Time' might be missing in input data
        columns_to_drop = ['Time', 'Amount']
        df = df.drop(columns_to_drop, axis=1, errors='ignore')

        # 3. Make Prediction
        prediction = model.predict(df)
        
        # Convert prediction (numpy array) to standard Python integer
        is_fraud = int(prediction[0]) 

        # 4. Return result
        return jsonify({'prediction': is_fraud,
                        'description': 'Fraud' if is_fraud == 1 else 'Non-Fraud'})

    except ValueError as ve:
        # Handle specific value errors (e.g., missing required columns)
        return jsonify({'error': str(ve)}), 400
        
    except Exception as e:
        # Handle general errors
        print(f"Prediction error: {e}")
        return jsonify({'error': 'Internal Server Error', 'details': str(e)}), 500


if __name__ == '__main__':
    # Run the Flask app
    print("Starting Flask server on http://127.0.0.1:5000/...")
    app.run(host='127.0.0.1', port=5000, debug=True)