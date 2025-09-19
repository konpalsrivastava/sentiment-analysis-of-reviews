import streamlit as st
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

##This app uses TF-IDF + Logistic Regression to classify reviews as positive or negative
#loading or training the baseline model

@st.cache_resource
def load_baseline_model():
    try:
        #if model already saved:
        with open("baseline_model.pkl", "rb") as f:
            model, vectorizer = pickle.load(f)
    except:
       #if not saved:
        sample_texts = [
            "I loved the movie, it was fantastic!",
            "The film was terrible, I hated it.",
            "An excellent performance and great story.",
            "Awful direction, very boring movie.",
        ]
        sample_labels = [1, 0, 1, 0]  # 1 = positive 0 = negative

        #vectorizer = TfidfVectorizer(stop_words="english")
        vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words="english", max_features=50000)
        X = vectorizer.fit_transform(sample_texts)

        model = LogisticRegression()
        model.fit(X, sample_labels)

        #saving the model for reuse
        with open("baseline_model.pkl", "wb") as f:
            pickle.dump((model, vectorizer), f)

    return model, vectorizer

model, vectorizer = load_baseline_model()

#application ui :
st.title("Baseline Sentiment Analysis App")
review = st.text_area("Enter your movie review:")

if st.button("Analyze Sentiment"):
    if review:
        #preprocess and transforming the input:
        review_clean = re.sub(r"[^a-zA-Z\s]", "", review.lower())
        X_input = vectorizer.transform([review_clean])

        #prediction:
        prediction = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0]

        #displaying:
        st.subheader("Prediction Result:")
        sentiment = "Positive" if prediction == 1 else "Negative"
        st.write(f"Sentiment: **{sentiment}**")
        st.write(f"Confidence Score: **{max(proba):.2%}**")

        if prediction == 1:
            st.success("This is a positive review.")
        else:
            st.error("This is a negative review.")
    else:
        st.warning("Please enter a review to analyze.")
