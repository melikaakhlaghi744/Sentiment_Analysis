import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from gensim.models import Word2Vec
Train_df=pd.read_csv("archive (1)/Train.csv")
Test_df=pd.read_csv("archive (1)/Test.csv")
Valid_df=pd.read_csv("archive (1)/Valid.csv")
nltk.download('stopwords',quiet=True)
stop_words=set(stopwords.words('english'))-{'no','not','nor'}
def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^a-z\s]','',text)
    return " ".join(w for w in text.split() if w not in stop_words)
for df in [Train_df,Test_df,Valid_df]:
    df["text"]=df["text"].apply(clean_text)
    df["tokens"]=df["text"].apply(str.split)
bow=CountVectorizer()
X_train_bow=bow.fit_transform(Train_df["text"])
X_valid_bow=bow.transform(Valid_df["text"])
X_test_bow=bow.transform(Test_df["text"])
tfidf=TfidfVectorizer()
X_train_tfidf=tfidf.fit_transform(Train_df["text"])
X_valid_tfidf=tfidf.transform(Valid_df["text"])
X_test_tfidf=tfidf.transform(Test_df["text"])
w2v=Word2Vec(Train_df["tokens"].tolist(),vector_size=100,window=5,min_count=1,workers=4,seed=42)
def get_vector(tokens):
    vectors=[w2v.wv[w] for w in tokens if w in w2v.wv]
    return np.mean(vectors,axis=0) if vectors else np.zeros(100)
X_train_w2v=np.array([get_vector(t) for t in Train_df["tokens"]])
X_valid_w2v=np.array([get_vector(t) for t in Valid_df["tokens"]])
X_test_w2v=np.array([get_vector(t) for t in Test_df["tokens"]])
results={}
for name,X_train,X_valid in [("BOW",X_train_bow,X_valid_bow),("TF-IDF",X_train_tfidf,X_valid_tfidf),("Word2Vec",X_train_w2v,X_valid_w2v)]:
    model=LogisticRegression(max_iter=1000)
    model.fit(X_train,Train_df["label"])
    pred=model.predict(X_valid)
    results[name]=accuracy_score(Valid_df["label"],pred)
    print(name,"Validation Accuracy:",results[name])
    X_test={"BOW":X_test_bow,"TF-IDF":X_test_tfidf,"Word2Vec":X_test_w2v}[name]
    print(name,"Test Accuracy:",accuracy_score(Test_df["label"],model.predict(X_test)))