from transformers import pipeline

#the pipeline function handles loading a model and its tokenizer
sentiment_pipeline = pipeline("sentiment-analysis")

#making a preditction on a random piece of text:
#the pipeline can be used directly on raw text
text = "The movie was so captivating, I couldn't look away from the screen."
result = sentiment_pipeline(text)

#prinitng the result:
#here the result is a list of dictionaries with the predicted label and a confidence score
print(f"Text: '{text}'")
print(f"Predicted Sentiment: {result[0]['label']}")
print(f"Confidence Score: {result[0]['score']:.2%}")

