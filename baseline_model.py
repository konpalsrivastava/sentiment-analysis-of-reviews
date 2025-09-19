##importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import string
import pickle

#NLP tools
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.stem import PorterStemmer #for stemming

#models
from sklearn.model_selection import train_test_split , GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

#for evaluation
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

##loading the data:
data = pd.read_csv(r'C:\Users\KIIT0001\Desktop\sentiment_analysis_of_reviews\IMDB Dataset.csv')  
print(data.head())
print(data['sentiment'].value_counts())

##basic eda
sns.countplot(x='sentiment', data=data)
plt.title("Sentiment Distribution")
plt.show()

data['review_length'] = data['review'].apply(lambda x: len(x.split()))
sns.histplot(data['review_length'], bins=50)
plt.title("review length distribution")
plt.show()

#truncating some review's length(hence keeping the minority class and removing the outliers too)
# 95th percentile review length
percentile_95 = data['review_length'].quantile(0.95)
print("95th percentile review length:", percentile_95)

#here we got the 95th percentile as 590 , meaning truncating is possible upto 590 words

cutoff = int(percentile_95)
#function for only truncating the longer reviews(to remove outliers)
def truncate_review(review, max_len=cutoff):
    words = review.split()
    if len(words) > max_len:
        return " ".join(words[:max_len]) #only keeping the first cutoff range words
    return review

data['truncated_review'] = data['review'].apply(truncate_review)
data['review_length'] = data['truncated_review'].apply(lambda x: len(x.split()))

#verifying the successful truncation:
plt.hist(data['review_length'], bins=50, alpha=0.7, color="skyblue")
plt.xlabel("Review length (words)")
plt.ylabel("Number of reviews")
plt.title("Review length distribution after truncation")
plt.show()

#counting positive vs negative reviews after truncation
print(data['sentiment'].value_counts())

sns.countplot(x='sentiment', data=data)
plt.title("Sentiment Distribution After TRUNCATION")
plt.show()
#since the sentiment distribution even after truncation is same hence no class imbalance

##text preprocessing:
def preprocess_text(text):
    text = text.lower()                          
    text = re.sub(r"<br />", " ", text)         
    text = re.sub(r"[^a-zA-Z]", " ", text)      
    words = text.split()
    words = [w for w in words if w not in stop_words] 

    stemmer = PorterStemmer()
    words = [stemmer.stem(w) for w in words]     # stemming
    return " ".join(words)

data['clean_review'] = data['review'].apply(preprocess_text)

#vectorization:
tfidf = TfidfVectorizer(max_features=5000 , ngram_range=(1,2) ,stop_words="english")  # use top 5000 words with using unigrams + bigrams
X = tfidf.fit_transform(data['clean_review']).toarray()
y = data['sentiment'].map({'positive':1, 'negative':0})

#training testing split:
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#training a baseline model:
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

#saving the model + vectorizer for use in streamlit (for speed, deployment and reusability)
with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)
