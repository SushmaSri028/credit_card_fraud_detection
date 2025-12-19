import requests
import json
import random

# --- 1. Define the API endpoint ---
url = 'http://127.0.0.1:5000/predict'
headers = {'Content-Type': 'application/json'}

# --- 2. Prepare the Input Data (One Transaction) ---
# The API expects a dictionary where each key corresponds to a feature 
# and the value is a list containing the feature value.
# V1 through V28 features are anonymized PCA components.

# IMPORTANT: You must provide a value for ALL columns used during training, 
# even if you are just using zeros or random data for a quick test.
# The data below is a non-fraudulent transaction sample.

test_data = {
    "Time": [random.randint(1000, 170000)], # Time feature (required by app.py for structure)
    "V1": [0.0], "V2": [0.0], "V3": [0.0], "V4": [0.0], "V5": [0.0], "V6": [0.0],
    "V7": [0.0], "V8": [0.0], "V9": [0.0], "V10": [0.0], "V11": [0.0], "V12": [0.0],
    "V13": [0.0], "V14": [0.0], "V15": [0.0], "V16": [0.0], "V17": [0.0], "V18": [0.0],
    "V19": [0.0], "V20": [0.0], "V21": [0.0], "V22": [0.0], "V23": [0.0], "V24": [0.0],
    "V25": [0.0], "V26": [0.0], "V27": [0.0], "V28": [0.0],
    "Amount": [50.0]
}

# --- 3. Send the Request ---
print(f"Sending POST request to {url}...")
print(f"Sample Amount: {test_data['Amount'][0]}")

try:
    response = requests.post(url, headers=headers, data=json.dumps(test_data))
    
    # Check for success status code
    if response.status_code == 200:
        print("\n--- SUCCESSFUL RESPONSE (200 OK) ---")
        print("API Response:")
        print(json.dumps(response.json(), indent=4))
    else:
        print(f"\n--- ERROR RESPONSE (Status Code {response.status_code}) ---")
        print("Response Text:", response.text)

except requests.exceptions.ConnectionError:
    print("\n[!] Connection Error: Make sure the 'app.py' Flask server is running in a SEPARATE terminal.")