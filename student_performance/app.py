import streamlit as st
import pandas as pd
import dill

# Load model
with open("artifacts/model.pkl", "rb") as f:
    model = dill.load(f)

# Load preprocessor
with open("artifacts/preprocessor.pkl", "rb") as f:
    preprocessor = dill.load(f)

st.title("🎓 Student Grade Prediction")

# -----------------------------
# INPUT FIELDS
# -----------------------------

school = st.selectbox("School", ["GP", "MS"])

sex = st.selectbox("Sex", ["M", "F"])

age = st.slider("Age", 15, 22, 17)

address = st.selectbox("Address", ["U", "R"])

famsize = st.selectbox("Family Size", ["LE3", "GT3"])

Pstatus = st.selectbox("Parent Status", ["T", "A"])

Medu = st.slider("Mother Education", 0, 4, 2)

Fedu = st.slider("Father Education", 0, 4, 2)

Mjob = st.selectbox(
    "Mother Job",
    ["teacher", "health", "services", "at_home", "other"]
)

Fjob = st.selectbox(
    "Father Job",
    ["teacher", "health", "services", "at_home", "other"]
)

reason = st.selectbox(
    "Reason",
    ["home", "reputation", "course", "other"]
)

guardian = st.selectbox(
    "Guardian",
    ["mother", "father", "other"]
)

traveltime = st.slider("Travel Time", 1, 4, 1)

studytime = st.slider("Study Time", 1, 4, 2)

failures = st.slider("Past Failures", 0, 4, 0)

schoolsup = st.selectbox("School Support", ["yes", "no"])

famsup = st.selectbox("Family Support", ["yes", "no"])

paid = st.selectbox("Paid Classes", ["yes", "no"])

activities = st.selectbox("Activities", ["yes", "no"])

nursery = st.selectbox("Nursery", ["yes", "no"])

higher = st.selectbox("Higher Education", ["yes", "no"])

internet = st.selectbox("Internet", ["yes", "no"])

romantic = st.selectbox("Romantic Relationship", ["yes", "no"])

famrel = st.slider("Family Relationship", 1, 5, 3)

freetime = st.slider("Free Time", 1, 5, 3)

goout = st.slider("Going Out", 1, 5, 3)

Dalc = st.slider("Workday Alcohol", 1, 5, 1)

Walc = st.slider("Weekend Alcohol", 1, 5, 1)

health = st.slider("Health", 1, 5, 3)

absences = st.slider("Absences", 0, 100, 5)

G1 = st.slider("G1 Grade", 0, 20, 10)

G2 = st.slider("G2 Grade", 0, 20, 10)

# -----------------------------
# PREDICT BUTTON
# -----------------------------

if st.button("Predict Final Grade"):

    input_df = pd.DataFrame({
        "school": [school],
        "sex": [sex],
        "age": [age],
        "address": [address],
        "famsize": [famsize],
        "Pstatus": [Pstatus],
        "Medu": [Medu],
        "Fedu": [Fedu],
        "Mjob": [Mjob],
        "Fjob": [Fjob],
        "reason": [reason],
        "guardian": [guardian],
        "traveltime": [traveltime],
        "studytime": [studytime],
        "failures": [failures],
        "schoolsup": [schoolsup],
        "famsup": [famsup],
        "paid": [paid],
        "activities": [activities],
        "nursery": [nursery],
        "higher": [higher],
        "internet": [internet],
        "romantic": [romantic],
        "famrel": [famrel],
        "freetime": [freetime],
        "goout": [goout],
        "Dalc": [Dalc],
        "Walc": [Walc],
        "health": [health],
        "absences": [absences],
        "G1": [G1],
        "G2": [G2]
    })

    transformed_data = preprocessor.transform(input_df)

    prediction = model.predict(transformed_data)

    st.success(f"Predicted Final Grade (G3): {prediction[0]:.2f}")