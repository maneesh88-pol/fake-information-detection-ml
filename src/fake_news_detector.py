"""Fake information detection using classic ML text classification.

Recreated portfolio implementation based on the published paper:
"Fake Information Detection by Gaining Knowledge of the Usage of Machine Learning"
IJISRT, May 2022.

Models: Naive Bayes, Logistic Regression, SVM (LinearSVC), Random Forest.
Features: TF-IDF word n-grams after basic text cleaning.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

STOPWORDS = {
    "the","a","an","and","or","to","of","in","on","for","with","is","are","was","were",
    "it","this","that","as","at","by","from","be","has","have","had","not","but",
}

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(words)

def build_models() -> dict[str, Pipeline]:
    vectorizer = lambda: TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    return {
        "naive_bayes": Pipeline([("tfidf", vectorizer()), ("clf", MultinomialNB())]),
        "logistic_regression": Pipeline([("tfidf", vectorizer()), ("clf", LogisticRegression(max_iter=1000))]),
        "svm": Pipeline([("tfidf", vectorizer()), ("clf", LinearSVC())]),
        "random_forest": Pipeline([("tfidf", vectorizer()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
    }

@dataclass
class Result:
    model: str
    accuracy: float
    report: str

def train_and_evaluate(texts: list[str], labels: list[int]) -> list[Result]:
    cleaned = [clean_text(t) for t in texts]
    x_train, x_test, y_train, y_test = train_test_split(
        cleaned, labels, test_size=0.25, random_state=42, stratify=labels
    )
    results = []
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        results.append(Result(name, accuracy_score(y_test, pred),
                              classification_report(y_test, pred, target_names=["real", "fake"], zero_division=0)))
    return sorted(results, key=lambda r: r.accuracy, reverse=True)

class FakeNewsDetector:
    """Train one model and predict real (0) / fake (1) for new text."""
    def __init__(self, model_name: str = "logistic_regression"):
        self.model = build_models()[model_name]

    def fit(self, texts: list[str], labels: list[int]):
        self.model.fit([clean_text(t) for t in texts], labels)
        return self

    def predict(self, text: str) -> dict:
        label = int(self.model.predict([clean_text(text)])[0])
        return {"label": label, "prediction": "fake" if label == 1 else "real"}
