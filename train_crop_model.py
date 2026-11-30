import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Crop dataset path
import os

print("Current Folder:", os.getcwd())
print("File Exists:", os.path.exists("dataset/Crop_Recommendation.csv/crop.csv"))

data = pd.read_csv("dataset/Crop_Recommendation.csv/crop.csv")


X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

print("Accuracy:", accuracy)

joblib.dump(model, "crop_model.pkl")

print("crop_model.pkl created successfully")