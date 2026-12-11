from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Cardio Risk Estimator", page_icon="❤️")

DATA = Path(__file__).parent / "cardio_train.csv"


@st.cache_resource(show_spinner="Training the model...")
def train_model():
    df = pd.read_csv(DATA, sep=";")
    df = df.drop(columns="id").drop_duplicates()
    # Remove values that are not realistic
    df = df[df["ap_hi"].between(80, 250)
            & df["ap_lo"].between(40, 150)
            & (df["ap_hi"] > df["ap_lo"])
            & df["height"].between(120, 220)
            & df["weight"].between(35, 200)].copy()
    df["age_years"] = df["age"] / 365.25
    df["BMI"] = df["weight"] / (df["height"] / 100) ** 2

    X = df.drop(columns=["cardio", "age"])
    y = df["cardio"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    recall = recall_score(y_test, model.predict(X_test))
    return model, list(X.columns), auc, recall


st.title("❤️ Cardiovascular Risk Estimator")
st.caption("A student project for learning. It is not medical advice.")

if not DATA.exists():
    st.error("cardio_train.csv is missing. Upload it next to app.py in the repo.")
    st.stop()

model, columns, auc, recall = train_model()

yes_no = {"No": 0, "Yes": 1}
levels = {"Normal": 1, "Above normal": 2, "Well above normal": 3}

left, right = st.columns(2)
with left:
    age = st.number_input("Age (years)", 30, 70, 50)
    gender = st.selectbox("Gender", ["Female", "Male"])
    height = st.number_input("Height (cm)", 120, 220, 165)
    weight = st.number_input("Weight (kg)", 35, 200, 65)
    ap_hi = st.number_input("Systolic BP", 80, 250, 120)
    ap_lo = st.number_input("Diastolic BP", 40, 150, 80)
with right:
    chol = st.selectbox("Cholesterol", list(levels))
    gluc = st.selectbox("Glucose", list(levels))
    smoke = st.selectbox("Smoker", list(yes_no))
    alco = st.selectbox("Drinks alcohol", list(yes_no))
    active = st.selectbox("Physically active", list(yes_no), index=1)

if st.button("Estimate risk", type="primary"):
    if ap_hi <= ap_lo:
        st.error("Systolic BP must be higher than diastolic BP.")
    else:
        row = {
            "gender": 1 if gender == "Female" else 2,
            "height": height, "weight": weight,
            "ap_hi": ap_hi, "ap_lo": ap_lo,
            "cholesterol": levels[chol], "gluc": levels[gluc],
            "smoke": yes_no[smoke], "alco": yes_no[alco],
            "active": yes_no[active],
            "age_years": age, "BMI": weight / (height / 100) ** 2,
        }
        prob = model.predict_proba(pd.DataFrame([row])[columns])[0, 1]
        st.metric("Model's estimated probability", f"{prob:.0%}")

with st.expander("About the model"):
    st.write("Logistic Regression, tested on data it was not trained on.")
    st.write(f"ROC-AUC: {auc:.3f}  |  Recall for disease cases: {recall:.3f}")
