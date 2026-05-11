import pandas as pd
import joblib

# Load saved model and label encoder
model = joblib.load(r"D:\predictive_maintenance\model\model.pkl")
label_encoder = joblib.load(r"D:\predictive_maintenance\model\label_encoder.pkl")

# Example sensor values
sample = pd.DataFrame([{
    "temperature": 12,
    "vibration": 5.6,
    "sound": 28
}])

# Predict
prediction = model.predict(sample)

# Convert numeric prediction back to text
status = label_encoder.inverse_transform(prediction)

# Display result
print("Predicted Status:", status[0])
