from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('../models/model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    area = float(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    bathrooms = int(request.form['bathrooms'])

    data = np.array([[area, bedrooms, bathrooms]])
    prediction = model.predict(data)

    return render_template('index.html', prediction_text=f'Predicted Price: {prediction[0]:.2f}')

if __name__ == "__main__":
    app.run(debug=True)