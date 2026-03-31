# backend/diagnose.py
from joblib import load
import numpy as np
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

vec = load(MODEL_DIR / "tfidf_vectorizer.joblib")
clf = load(MODEL_DIR / "svm_model.joblib")

def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

tests = [
    "the product is bad",
    "absolutely terrible waste of money",
    "love this product amazing quality",
    "premium feel",
    "it arrived on time",
]

print("Classes:", clf.classes_)
print("-" * 50)
for t in tests:
    cleaned = clean_text(t)
    X = vec.transform([cleaned])
    proba = clf.predict_proba(X)[0]
    pred = clf.predict(X)[0]
    for label, p in zip(clf.classes_, proba):
        print(f"  {label}: {p:.3f}", end="  ")
    print(f"→ predicted: {pred}  | text: '{t}'")