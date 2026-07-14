from flask import Flask, render_template, request
import numpy as np
import joblib
from sklearn.datasets import load_iris

app = Flask(__name__)

# Load model
model = joblib.load("iris_ann.pkl")
scaler = joblib.load("scaler.pkl")

iris = load_iris()
flower_names = iris.target_names


@app.route("/")
def home():
    return render_template(
        "index.html",
        prediction="Waiting...",
        confidence=0
    )


@app.route("/predict", methods=["POST"])
def predict():
    sl = float(request.form["sepal_length"])
    sw = float(request.form["sepal_width"])
    pl = float(request.form["petal_length"])
    pw = float(request.form["petal_width"])

    sample = np.array([[sl, sw, pl, pw]])
    sample = scaler.transform(sample)

    prediction = model.predict(sample)
    probability = model.predict_proba(sample)

    flower = flower_names[prediction[0]]
    confidence = round(np.max(probability) * 100, 2)

    return render_template(
        "index.html",
        prediction=flower.title(),
        confidence=confidence
    )


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)