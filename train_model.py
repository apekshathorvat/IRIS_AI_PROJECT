import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ANN Model
model = MLPClassifier(
    hidden_layer_sizes=(10,10),
    max_iter=1000,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy*100)

# Save model
joblib.dump(model, "iris_ann.pkl")
joblib.dump(scaler, "scaler.pkl")

# ---------- Accuracy Graph ----------

plt.figure(figsize=(5,4))

plt.bar(
    ["Accuracy"],
    [accuracy*100]
)

plt.ylim(0,100)

plt.ylabel("Accuracy (%)")

plt.title("ANN Model Accuracy")

plt.text(
    0,
    accuracy*100+2,
    f"{accuracy*100:.2f}%",
    ha="center",
    fontsize=12
)

plt.savefig("static/accuracy.png")

plt.close()

print("Accuracy graph saved!")