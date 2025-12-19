import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load Data
# IMPORTANT: Ensure 'creditcard.csv' is in the same directory.
try:
    data = pd.read_csv('creditcard.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'creditcard.csv' not found. Please download the dataset.")
    exit()
except Exception as e:
    print(f"An error occurred while loading the data: {e}")
    exit()

# 2. Preprocessing
# Initialize the StandardScaler
scaler = StandardScaler()

# Check and normalize the 'Amount' feature
if 'Amount' in data.columns:
    # Normalize 'Amount' feature and create a new column
    data['NormalizedAmount'] = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
else:
    print("Error: 'Amount' column not found, which is required for scaling.")
    exit()

# 3. Feature Selection & Splitting
# Define columns to drop:
# - 'Amount': Dropping the original, unscaled amount since we use 'NormalizedAmount'.
# - 'Time' and 'id': Non-predictive features that can cause errors if present in training but not testing.
columns_to_drop = ['Amount', 'Time', 'id']

# Drop the columns. The errors='ignore' ensures the script doesn't crash 
# if 'Time' or 'id' are missing in some versions of the CSV.
data = data.drop(columns_to_drop, axis=1, errors='ignore') 
print(f"Columns after dropping: {data.columns.tolist()}")

# Separate features (X) and target (y)
X = data.drop('Class', axis=1)
y = data['Class']

# Split data into training and testing sets (80% train, 20% test)
# stratify=y is crucial for imbalanced data (like fraud)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Model Training
print("\nTraining Random Forest Classifier...")
# class_weight='balanced' handles the severe imbalance in the fraud data
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
model.fit(X_train, y_train)
print("Training complete.")

# 5. Evaluation 
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 6. Model Persistence (Saving the model and the scaler)
joblib.dump(model, 'fraud_model.pkl')
joblib.dump(scaler, 'scaler.pkl') 

print("\nModel saved to 'fraud_model.pkl'")
print("Scaler saved to 'scaler.pkl'")