
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="AI Social Bot Detection",
    page_icon="🤖",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "random_forest_model_compressed.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

st.title("AI-Based Social Media Bot Detection")
st.write("Machine Learning Based Bot and Human Account Classification")

st.divider()

st.subheader("Enter Social Media Account Details")

col1, col2 = st.columns(2)

with col1:
    default_profile = st.selectbox("Default Profile", [0, 1])
    default_profile_image = st.selectbox("Default Profile Image", [0, 1])
    favourites_count = st.number_input("Favourites Count", min_value=0)
    followers_count = st.number_input("Followers Count", min_value=0)
    friends_count = st.number_input("Friends Count", min_value=0)

with col2:
    geo_enabled = st.selectbox("Geo Enabled", [0, 1])
    statuses_count = st.number_input("Statuses Count", min_value=0)
    verified = st.selectbox("Verified", [0, 1])
    average_tweets_per_day = st.number_input(
        "Average Tweets Per Day", min_value=0.0
    )
    account_age_days = st.number_input(
        "Account Age (Days)", min_value=1
    )

if st.button("Detect Account", type="primary"):

    input_data = pd.DataFrame([{
        "default_profile": default_profile,
        "default_profile_image": default_profile_image,
        "favourites_count": favourites_count,
        "followers_count": followers_count,
        "friends_count": friends_count,
        "geo_enabled": geo_enabled,
        "statuses_count": statuses_count,
        "verified": verified,
        "average_tweets_per_day": average_tweets_per_day,
        "account_age_days": account_age_days
    }])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.divider()
    st.subheader("Detection Result")

    if prediction == 1:
        st.error("BOT ACCOUNT DETECTED")
    else:
        st.success("GENUINE HUMAN ACCOUNT")

    st.write("Bot Probability:", f"{probability[1]*100:.2f}%")
    st.write("Human Probability:", f"{probability[0]*100:.2f}%")

st.divider()

st.header("Explainable AI (XAI)")
st.write(
    "This section explains which account features are important "
    "for the Random Forest model."
)

importance = pd.DataFrame({
    "Feature": model.feature_names_in_ if hasattr(model, "feature_names_in_")
               else [
                   "default_profile", "default_profile_image",
                   "favourites_count", "followers_count", "friends_count",
                   "geo_enabled", "statuses_count", "verified",
                   "average_tweets_per_day", "account_age_days"
               ],
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

st.subheader("Feature Importance")
st.bar_chart(importance.set_index("Feature"))

st.subheader("SHAP Summary Plot")

shap_image = os.path.join(BASE_DIR, "graphs", "shap_summary.png")

if os.path.exists(shap_image):
    st.image(shap_image, caption="SHAP Explanation - Bot Detection",
             use_container_width=True)
else:
    st.warning("SHAP graph not found in graphs folder.")

st.divider()

st.caption(
    "Academic project demonstration. Predictions are estimates, "
    "not definitive proof of account authenticity."
)
