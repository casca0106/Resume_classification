
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained logistic regression model
model = joblib.load('logistic_model.pkl')

@app.route('/')
def home():
    return "Logistic Regression Model is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input features from request
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)  # Ensure 2D input
        prediction = model.predict(features)
        return jsonify({'prediction': int(prediction[0])})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
