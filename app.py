
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["Pclass", "Sex", "Age", "Fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Survival Prediction")
st.write("Predict the survival probability of a Titanic passenger.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.radio("Gender", ["Female", "Male"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        row = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        chance = model.predict_proba(row)[0][1]

        st.metric(
            "Estimated Chance of Survival",
            f"{chance:.0%}"
        )

    except FileNotFoundError:
        st.error("Model file is missing. Please upload model.joblib.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.caption(
    "Educational project trained on the historical Titanic dataset."
)
