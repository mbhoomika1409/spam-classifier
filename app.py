from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import re
from nltk.corpus import stopwords

app = FastAPI()

with open('model.pkl', 'rb') as f:
    model, vectorizer = pickle.load(f)

stop_words = set(stopwords.words('english'))

class Message(BaseModel):
    text: str

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)

@app.post("/predict")
def predict(msg: Message):
    cleaned = clean_text(msg.text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    return {"prediction": "spam" if pred == 1 else "ham"}