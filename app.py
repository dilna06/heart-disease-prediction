import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Same saved model and scaler as before
model = joblib.load('heart_disease_rf_model.pkl')
scaler = joblib.load('scaler.pkl')

# Order the model was trained on
FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        values = [float(request.form[f]) for f in FEATURES]
    except (KeyError, ValueError):
        return jsonify(error='Please check the values and try again.'), 400

    x = scaler.transform(np.array([values]))

    # IMPORTANT: in heart.csv, target = 1 means the HEALTHIER group
    # (younger, higher max heart rate, less exercise chest pain, fewer blocked vessels).
    # So the model's probability of class 1 is the chance of being healthy,
    # and the risk is the opposite.
    healthy_probability = model.predict_proba(x)[0][1]
    risk = round((1 - healthy_probability) * 100, 1)

    return jsonify(risk=risk)


if __name__ == '__main__':
    app.run(debug=True)