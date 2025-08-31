import streamlit as st
import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("city_day_balanced.csv")

if "City" in df.columns:
    df = df.drop("City", axis=1)

X = df.drop("AQI_Bucket", axis=1)
y = df["AQI_Bucket"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

st.title("🌍 Air Quality Prediction App")
st.write("Enter pollutant values to predict the AQI Bucket")

input_data = {}
for col in X.columns:
    input_data[col] = st.number_input(f"{col}", value=float(X[col].mean()))

if st.button("Predict"):
    input_df = pd.DataFrame([input_data])
    pred = model.predict(input_df)[0]
    predicted_label = le.inverse_transform([pred])[0]
    st.success(f"✅ Predicted AQI Bucket: {predicted_label}")


