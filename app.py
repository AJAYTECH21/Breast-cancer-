
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import streamlit as st

# Load data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict test data for accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Streamlit UI
st.title("🧠 Breast Cancer Prediction App")
st.write("This app uses a Random Forest Classifier to predict if a tumor is Benign or Malignant.")

st.subheader("Enter the tumor features:")
user_input = {}
for feature in data.feature_names:
    user_input[feature] = st.number_input(feature, value=float(X[feature].mean()))

input_df = pd.DataFrame([user_input])

if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    result = "Malignant" if prediction == 0 else "Benign"
    st.success(f"Prediction: {result}")

st.info(f"Model Test Accuracy: {accuracy:.2%}")
