# Sentiment analysis of movie reviews
A machine learning project that classifies IMDB movie reviews as positive or negative using both classical ML and transformer models.

##overview
This project develops and deploys two distinct machine learning models to classify movie reviews as either positive or negative.
The project demonstrates a full end-to-end workflow - from data preprocessing to model deployment.

##Methodology

Traditional Approach (Baseline Model):
The baseline model follows a classical machine learning pipeline for text classification.
Preprocessing: Text was cleaned by converting to lowercase removing punctuation and stop words and applying stemming.
Feature Extraction: A TfidfVectorizer was used to convert the cleaned text into a numerical feature matrix.
Model: A LogisticRegression or MultinomialNB classifier was trained from scratch on the TF-IDF features.

Advanced Approach (Transformers Model):
The advanced model leverages modern deep learning and natural language processing techniques for superior performance.
Model: A pre-trained sentiment analysis model from the Hugging Face transformers library was used.
Pipeline: The pipeline function was used to handle all preprocessing, tokenization, and prediction in a single, efficient step. 
This model understands the context and meaning of words, unlike the traditional approach.

##conclusion:
This project successfully demonstrates a full machine learning workflow for sentiment analysis from data preprocessing to model deployment. 
The advanced model, powered by the transformers library, showed superior performance compared to the traditional baseline, confirming the power of modern deep learning for NLP tasks. 
This project provides a valuable tool for businesses to automatically classify reviews and gain instant insights into customer feedback.
Both models were evaluated on the same test set.
The advanced model, as expected, achieved a higher performance due to its contextual understanding of language.



