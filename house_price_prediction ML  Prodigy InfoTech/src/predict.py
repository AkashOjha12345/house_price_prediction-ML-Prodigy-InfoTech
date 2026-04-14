import joblib
import numpy as np

# Load model
model = joblib.load('../models/model.pkl')

def predict_price(area, bedrooms, bathrooms):
    data = np.array([[area, bedrooms, bathrooms]])
    prediction = model.predict(data)
    return prediction[0]

# Example
if __name__ == "__main__":
    price = predict_price(2000, 3, 2)
    print("Predicted Price:", price)