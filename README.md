
# AI-Based Social Media Bot Detection Using Machine Learning and Explainable AI

## 1. Project Overview
This project detects whether a social media account is a Bot or a Genuine Human Account using Machine Learning techniques.

The system uses a Random Forest classification model and Explainable AI (XAI) techniques to understand the importance of different account features.

A Streamlit web application allows users to enter account details and get predictions.

## 2. Objectives
- Detect automated bot accounts on social media.
- Classify accounts into Bot and Human categories.
- Compare multiple Machine Learning algorithms.
- Explain model decisions using Feature Importance and SHAP.
- Develop an interactive web application for prediction.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Streamlit
- Joblib
- GitHub

## 4. Dataset
The project uses a Twitter Bot Detection dataset.

Dataset source:
https://huggingface.co/datasets/nahiar/twitter_bot_detection

The cleaned dataset contains 37,438 records and 10 input features.

## 5. Machine Learning Algorithms
Three classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

Random Forest achieved the best accuracy of 87.87% among the evaluated models.

## 6. Input Features
- default_profile
- default_profile_image
- favourites_count
- followers_count
- friends_count
- geo_enabled
- statuses_count
- verified
- average_tweets_per_day
- account_age_days

## 7. Explainable AI
The project includes:
- Feature Importance
- SHAP Summary Plot

These techniques help explain which features influence the model's predictions.

## 8. Web Application
The application is developed using Streamlit.

Main features:
- Account detail input form
- Bot or Human prediction
- Bot probability
- Human probability
- Feature Importance visualization
- SHAP explanation

## 9. Model Performance
Best Model: Random Forest

Accuracy: 87.87%

Note: Accuracy is based on the project's test dataset.

## 10. Project Structure
- app.py
- requirements.txt
- random_forest_model_compressed.pkl
- scaler.pkl
- cleaned_bot_dataset.csv
- account_distribution.png
- confusion_matrix.png
- model_comparison.png
- shap_summary.png

## 11. Run Locally

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

## 12. Limitations
- Predictions depend on the quality of the dataset.
- The model may not detect every type of bot account.
- Social media behavior changes over time.
- Predictions are estimates and should not be treated as definitive proof.

## 13. Future Scope
- Use larger and more recent datasets.
- Add deep learning models.
- Support multiple social media platforms.
- Improve detection of sophisticated automated accounts.

## 14. Conclusion
This project demonstrates how Machine Learning and Explainable AI can be used to classify social media accounts as Bots or Genuine Human Accounts.

The Random Forest model achieved 87.87% accuracy on the test dataset, and the Streamlit application provides an interactive interface for predictions.
