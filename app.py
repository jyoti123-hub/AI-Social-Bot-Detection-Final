

import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Social Bot Detection",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- CUSTOM LIGHT THEME ----------------
st.markdown("""
<style>
.stApp {
    background-color: #F5F8FC;
    color: #172B4D;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5EAF2;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #17365D !important;
    font-weight: 700 !important;
}

p, label {
    color: #52647A;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EAF2;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20, 50, 90, 0.04);
}

.stButton > button {
    background-color: #1769AA;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.4rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #0F4F86;
    color: white;
    border: none;
}

[data-testid="stForm"] {
    background-color: white;
    padding: 22px;
    border: 1px solid #E4EAF2;
    border-radius: 12px;
}

hr {
    border-color: #E5EAF2;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model_path = os.path.join(
        BASE_DIR, "random_forest_model_compressed.pkl"
    )
    scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    return model, scaler

try:
    model, scaler = load_model()
    st.write("Model Classes:", model.classes_)
    st.write("Bot probability index:", list(model.classes_).index(1))
    st.write("Human probability index:", list(model.classes_).index(0))
except Exception as e:
    st.error("Model files could not be loaded.")
    st.info(
        "Please keep random_forest_model_compressed.pkl "
        "and scaler.pkl in the same folder as app.py."
    )
    st.stop()


# ---------------- FEATURE NAMES ----------------
feature_names = [
    "default_profile",
    "default_profile_image",
    "favourites_count",
    "followers_count",
    "friends_count",
    "geo_enabled",
    "statuses_count",
    "verified",
    "average_tweets_per_day",
    "account_age_days"
]


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🤖 BotDetect AI")
    st.caption("Social Media Intelligence Platform")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Account Detection",
            "Model Analytics",
            "Dataset Insights",
            "Explainable AI",
            "About Project"
        ]
    )

    st.divider()
    st.caption("Machine Learning Project")
    st.caption("Random Forest Classifier")
    st.caption("Academic Demonstration")


# ---------------- HEADER ----------------
st.markdown(
    "<h1>AI-Based Social Media Bot Detection</h1>",
    unsafe_allow_html=True
)
st.caption(
    "Intelligent account classification using Machine Learning "
    "and Explainable AI"
)
st.divider()


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================
if page == "Overview":

    st.subheader("Project Overview")
    st.write(
        "An intelligent machine learning system designed to "
        "classify social media accounts as Bot or Human "
        "using account-related features."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", "37,438")
    c2.metric("Model Accuracy", "87.87%")
    c3.metric("Input Features", "10")
    c4.metric("Selected Model", "Random Forest")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("### 🎯 Project Objectives")
        st.write("- Detect potentially automated accounts")
        st.write("- Classify accounts as Bot or Human")
        st.write("- Compare machine learning algorithms")
        st.write("- Understand important prediction features")

    with right:
        st.markdown("### ⚙️ Technology Stack")
        st.write("- Python")
        st.write("- Pandas and NumPy")
        st.write("- Scikit-learn")
        st.write("- Streamlit")
        st.write("- SHAP Explainable AI")

    st.divider()
    st.info(
        "Use the Account Detection section to test an account "
        "using its profile information."
    )


# ==================================================
# PAGE 2: ACCOUNT DETECTION
# ==================================================
elif page == "Account Detection":

    st.subheader("🔍 Social Media Account Detection")
    st.write(
        "Enter the account details below to generate a "
        "machine learning prediction."
    )

    with st.form("detection_form"):

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Profile Information")

            default_profile = st.selectbox(
                "Default Profile", [0, 1]
            )
            default_profile_image = st.selectbox(
                "Default Profile Image", [0, 1]
            )
            verified = st.selectbox(
                "Verified", [0, 1]
            )
            geo_enabled = st.selectbox(
                "Geo Enabled", [0, 1]
            )
            account_age_days = st.number_input(
                "Account Age (Days)", min_value=1, value=1000
            )

        with col2:
            st.markdown("#### Account Activity")

            favourites_count = st.number_input(
                "Favourites Count", min_value=0, value=100
            )
            followers_count = st.number_input(
                "Followers Count", min_value=0, value=500
            )
            friends_count = st.number_input(
                "Friends Count", min_value=0, value=300
            )
            statuses_count = st.number_input(
                "Statuses Count", min_value=0, value=2000
            )
            average_tweets_per_day = st.number_input(
                "Average Tweets Per Day",
                min_value=0.0,
                value=5.0
            )

        submitted = st.form_submit_button(
            "🔍 Detect Account",
            use_container_width=True
        )

    if submitted:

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

        bot_probability = probability[1] * 100
        human_probability = probability[0] * 100

        st.divider()
        st.subheader("Detection Results")

        if prediction == 1:
            st.error("🤖 BOT ACCOUNT DETECTED")
        else:
            st.success("👤 GENUINE HUMAN ACCOUNT")

        r1, r2 = st.columns(2)

        r1.metric(
            "Bot Probability",
            f"{bot_probability:.2f}%"
        )
        r2.metric(
            "Human Probability",
            f"{human_probability:.2f}%"
        )

        st.markdown("#### Prediction Probability")

        st.write("Bot")
        st.progress(int(round(bot_probability)))

        st.write("Human")
        st.progress(int(round(human_probability)))

        st.caption(
            "Probabilities are model estimates and do not "
            "prove the authenticity of an account."
        )


# ==================================================
# PAGE 3: MODEL ANALYTICS
# ==================================================
elif page == "Model Analytics":

    st.subheader("📊 Model Performance Analytics")

    st.write(
        "Comparison of the machine learning algorithms "
        "evaluated during the project."
    )

    performance = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ],
        "Accuracy": [
            75.55,
            82.33,
            87.87
        ]
    })

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        performance.set_index("Model")
    )

    st.divider()

    st.markdown("### Confusion Matrix")

    confusion_path = os.path.join(
        BASE_DIR, "confusion_matrix.png"
    )

    if os.path.exists(confusion_path):
        st.image(
            confusion_path,
            caption="Random Forest Confusion Matrix",
            use_container_width=True
        )
    else:
        st.warning("Confusion matrix image not found.")


# ==================================================
# PAGE 4: DATASET INSIGHTS
# ==================================================

elif page == "Dataset Insights":

    st.subheader("📁 Dataset Intelligence")
    st.write(
        "Explore account statistics and distribution "
        "from the actual cleaned dataset."
    )

    dataset_path = os.path.join(
        BASE_DIR, "cleaned_bot_dataset.csv"
    )

    if os.path.exists(dataset_path):

        df = pd.read_csv(dataset_path)

        total_records = len(df)
        bot_count = (df["account_type"].str.lower() == "bot").sum()
        human_count = (df["account_type"].str.lower() == "human").sum()

        bot_percent = (
            bot_count / total_records * 100
            if total_records else 0
        )

        human_percent = (
            human_count / total_records * 100
            if total_records else 0
        )

        st.markdown("### Dataset Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Records", f"{total_records:,}")
        c2.metric("Bot Accounts", f"{bot_count:,}")
        c3.metric("Human Accounts", f"{human_count:,}")

        st.divider()

        st.markdown("### Account Distribution")

        c1, c2 = st.columns(2)

        c1.metric("Bot Percentage", f"{bot_percent:.2f}%")
        c2.metric("Human Percentage", f"{human_percent:.2f}%")

        distribution = pd.DataFrame({
            "Account Type": ["Bot", "Human"],
            "Count": [bot_count, human_count]
        })

        st.bar_chart(
            distribution.set_index("Account Type")
        )

        st.divider()

        st.markdown("### Account Statistics")

        stats = pd.DataFrame({
            "Metric": [
                "Average Followers",
                "Average Friends",
                "Average Favourites",
                "Average Account Age (Days)",
                "Average Tweets Per Day"
            ],
            "Value": [
                round(df["followers_count"].mean(), 2),
                round(df["friends_count"].mean(), 2),
                round(df["favourites_count"].mean(), 2),
                round(df["account_age_days"].mean(), 2),
                round(df["average_tweets_per_day"].mean(), 2)
            ]
        })

        st.dataframe(
            stats,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.markdown("### Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Showing 10 sample records out of {total_records:,} total records."
        )

    else:
        st.error(
            "cleaned_bot_dataset.csv not found. "
            "Please keep it in the same folder as app.py."
        )

# ==================================================
# PAGE 5: EXPLAINABLE AI
# ==================================================

elif page == "Explainable AI":

    st.subheader("🧠 Explainable Artificial Intelligence")

    st.write(
        "Understand which account characteristics have "
        "the greatest influence on the Random Forest model."
    )

    feature_names_used = (
        model.feature_names_in_
        if hasattr(model, "feature_names_in_")
        else feature_names
    )

    importance = pd.DataFrame({
        "Feature": feature_names_used,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance", ascending=False
    )

    total_importance = importance["Importance"].sum()

    if total_importance > 0:
        importance["Importance (%)"] = (
            importance["Importance"] / total_importance
        ) * 100
    else:
        importance["Importance (%)"] = 0

    st.markdown("### Most Influential Feature")

    top_feature = importance.iloc[0]

    c1, c2 = st.columns(2)

    c1.metric(
        "Top Feature",
        top_feature["Feature"]
    )

    c2.metric(
        "Importance Score",
        f"{top_feature['Importance (%)']:.2f}%"
    )

    st.divider()

    st.markdown("### Top 5 Important Features")

    top_5 = importance.head(5)

    st.bar_chart(
        top_5.set_index("Feature")["Importance (%)"]
    )

    st.markdown("### Complete Feature Importance")

    st.dataframe(
        importance[
            ["Feature", "Importance", "Importance (%)"]
        ].round(4),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### SHAP Summary Plot")

    shap_image = os.path.join(
        BASE_DIR, "shap_summary.png"
    )

    if os.path.exists(shap_image):
        st.image(
            shap_image,
            caption="SHAP Summary - Global Model Explanation",
            use_container_width=True
        )
    else:
        st.warning("SHAP summary graph not found.")

    st.info(
        "Feature importance shows the relative contribution "
        "of features across the model. SHAP provides additional "
        "insight into how features influence model predictions. "
        "These are global explanations, not live explanations "
        "for an individual prediction."
    )


# ==================================================
# PAGE 6: ABOUT PROJECT
# ==================================================
elif page == "About Project":

    st.subheader("About the Project")

    st.write(
        "AI-Based Social Media Bot Detection is a machine "
        "learning project that classifies social media "
        "accounts into Bot and Human categories."
    )

    st.markdown("### Project Information")

    st.write("**Project Domain:** Artificial Intelligence and Machine Learning")
    st.write("**Best Algorithm:** Random Forest Classifier")
    st.write("**Model Accuracy:** 87.87%")
    st.write("**Dataset Size:** 37,438 records")
    st.write("**Input Features:** 10")
    st.write("**Interface:** Streamlit")

    st.markdown("### Limitations")

    st.write(
        "- Predictions depend on the quality of input data."
    )
    st.write(
        "- Model predictions are estimates, not definitive proof."
    )
    st.write(
        "- Dataset patterns may not represent every social media platform."
    )

    st.markdown("### Future Scope")

    st.write(
        "- Integration with live social media data."
    )
    st.write(
        "- Evaluation on larger and more diverse datasets."
    )
    st.write(
        "- More advanced explainability methods."
    )


# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "AI-Based Social Media Bot Detection | "
    "Academic Project Demonstration | "
    "Predictions are estimates, not definitive proof of account authenticity."
)

