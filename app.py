from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Model load
model = joblib.load("house_price_model.pkl")

def preprocess_input(city, area, bhk, bathroom, age, rating):
    # One-hot for city
    if city == "Delhi":
        city_data = [1, 0, 0, 0]
    elif city == "Mumbai":
        city_data = [0, 1, 0, 0]
    elif city == "Pune":
        city_data = [0, 0, 1, 0]
    else:  # Bangalore
        city_data = [0, 0, 0, 1]

    final_input = city_data + [area, bhk, bathroom, age, rating]
    return np.array([final_input])  # 2D array

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    city = request.form['city']
    area = float(request.form['area'])
    bhk = int(request.form['bhk'])
    bathroom = int(request.form['bathroom'])
    age = float(request.form['age'])
    rating = float(request.form['rating'])

    final_array = preprocess_input(city, area, bhk, bathroom, age, rating)
    prediction = model.predict(final_array)[0]

    return render_template("index.html", result=round(prediction, 2))

if __name__ == "__main__":
    app.run(debug=True)