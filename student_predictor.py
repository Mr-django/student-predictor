import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.title("🎓 Student Pass/Fail Predictor")

# ---------- Model banana aur pickle file save karna ----------
def train_and_save():
    df = pd.read_csv("students.csv")
    X = df.drop("result", axis=1)
    y = df["result"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    joblib.dump(model, "model.pkl")      # <-- pickle file yahan banti hai
    return model

# model.pkl hai to load karo, nahi hai to banao
if os.path.exists("model.pkl"):
    model = joblib.load("model.pkl")
else:
    model = train_and_save()

# ---------- Inputs ----------
study_hours = st.slider("Study hours", 0.0, 10.0, 5.0)
attendance = st.slider("Attendance (%)", 40, 100, 75)
sleep_hours = st.slider("Sleep hours", 4.0, 9.0, 7.0)
previous_score = st.slider("Previous score", 0, 100, 60)

# ---------- Predict ----------
if st.button("Predict"):
    data = pd.DataFrame(
        [[study_hours, attendance, sleep_hours, previous_score]],
        columns=["study_hours", "attendance", "sleep_hours", "previous_score"],
    )
    result = model.predict(data)[0]
    if result == 1:
        st.success("Pass ✅")
    else:
        st.error("Fail ❌")
