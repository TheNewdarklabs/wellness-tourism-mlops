# Streamlit front end for the Wellness Tourism Package model.
# Loads the model bundle that the GitHub Actions pipeline commits to this folder.
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
MODEL_FILE = HERE / "wellness_model.joblib"
CARD_FILE = HERE / "model_card.json"

st.set_page_config(page_title="Wellness Package Predictor", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)


def load_card():
    if CARD_FILE.exists():
        return json.loads(CARD_FILE.read_text())
    return {}


st.title("Wellness Tourism Package: purchase predictor")
st.caption("Visit with Us | sales team tool. Fill in the customer details "
           "and check how likely they are to buy before making the call.")

if not MODEL_FILE.exists():
    st.error("No trained model found yet. The GitHub Actions pipeline commits "
             "`wellness_model.joblib` to this folder after it finishes. "
             "Re-run the workflow, then reboot the app.")
    st.stop()

bundle = load_bundle()
model, threshold = bundle["pipeline"], bundle["threshold"]
card = load_card()

with st.sidebar:
    st.subheader("Model in use")
    pretty = {"xgboost": "XGBoost", "random_forest": "Random Forest",
              "gradient_boosting": "Gradient Boosting"}
    st.write(f"**Algorithm:** {pretty.get(bundle['model_name'], bundle['model_name'])}")
    st.write(f"**Decision cut-off:** {threshold:.2f}")
    if card:
        m = card.get("test_metrics", {})
        st.write(f"**Test F1:** {m.get('f1', 0):.3f}")
        st.write(f"**Test recall:** {m.get('recall', 0):.3f}")
        st.write(f"**Test ROC-AUC:** {m.get('roc_auc', 0):.3f}")
        st.write(f"**Trained (UTC):** {card.get('trained_at_utc', '-')}")

with st.form("customer"):
    st.subheader("Customer profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", min_value=18, max_value=80, value=35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business"])
    with c2:
        income = st.number_input("Monthly income", min_value=1000, max_value=100000,
                                 value=22000, step=500)
        city_tier = st.selectbox("City tier", [1, 2, 3])
        passport = st.radio("Valid passport?", ["No", "Yes"], horizontal=True)
        own_car = st.radio("Owns a car?", ["No", "Yes"], horizontal=True)
    with c3:
        persons = st.number_input("People on the trip", min_value=1, max_value=5, value=3)
        children = st.number_input("Children under 5 on the trip", min_value=0,
                                   max_value=3, value=1)
        trips = st.number_input("Trips per year", min_value=1, max_value=25, value=3)
        star = st.selectbox("Preferred hotel star", [3, 4, 5])

    st.subheader("Sales interaction")
    d1, d2, d3 = st.columns(3)
    with d1:
        contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
        product = st.selectbox("Product pitched",
                               ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    with d2:
        duration = st.number_input("Pitch duration (minutes)", min_value=1,
                                   max_value=60, value=15)
        followups = st.number_input("Number of follow-ups", min_value=0,
                                    max_value=10, value=4)
    with d3:
        satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    # one-row dataframe with the same column names the model was trained on
    row = pd.DataFrame([{
        "Age": age,
        "CityTier": city_tier,
        "DurationOfPitch": duration,
        "NumberOfPersonVisiting": persons,
        "NumberOfFollowups": followups,
        "PreferredPropertyStar": star,
        "NumberOfTrips": trips,
        "Passport": 1 if passport == "Yes" else 0,
        "PitchSatisfactionScore": satisfaction,
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": children,
        "MonthlyIncome": income,
        "TypeofContact": contact,
        "Occupation": occupation,
        "Gender": gender,
        "ProductPitched": product,
        "MaritalStatus": marital,
    }])[bundle["features"]]

    prob = float(model.predict_proba(row)[0, 1])
    likely = prob >= threshold

    left, right = st.columns([1, 2])
    with left:
        st.metric("Purchase probability", f"{prob:.1%}")
    with right:
        if likely:
            st.success(f"Likely buyer (score {prob:.2f} is above the {threshold:.2f} "
                       "cut-off). Worth prioritising for a call.")
        else:
            st.warning(f"Unlikely buyer (score {prob:.2f} is below the {threshold:.2f} "
                       "cut-off). Lower priority for this campaign.")

    with st.expander("Input sent to the model"):
        st.dataframe(row, hide_index=True)
