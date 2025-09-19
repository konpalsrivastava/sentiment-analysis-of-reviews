import streamlit as st
from transformers import pipeline

#this is a streamlit decorator which tells the app to run the get_sentiment_pipeline() function only once and cache the result
#crucial for a large model as it prevents the model from being reloaded every time the user interacts with the app therefore making it fast and efficient
@st.cache_resource
def get_sentiment_pipeline():
    #downloading a pre-trained sentiment analysis model
    #handling all the preprocessing and prediction logic
    return pipeline("sentiment-analysis")

sentiment_pipeline = get_sentiment_pipeline()

st.title('Advanced sentiment analysis app')
st.write('Enter a movie review to get a sentiment prediction:')

review = st.text_area('Movie review:')

if st.button('Analyze Sentiment'):
    if review:
        #getting the prediction from the pipeline
        #the pipeline automatically handles the text preprocessing
        result = sentiment_pipeline(review)[0] ##core prediction line as it passes the user's raw text to the pipeline which handles all the preprocessing and model prediction
        #the [0] extracts the first and only result from the returned list
        
        #displaying the result:
        st.subheader('Prediction Result:')
        st.write(f"The sentiment is: **{result['label']}**")
        st.write(f"Confidence Score: **{result['score']:.2%}**")

        if result['label'] == 'POSITIVE':
            st.success('This is a positive review')
        else:
            st.error('This is a negative review')
    else:
        st.warning('Please enter a review to analyze-')