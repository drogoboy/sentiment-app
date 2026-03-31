# backend/train_svm.py
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score
from joblib import dump

# ------------------- CLI -------------------
parser = argparse.ArgumentParser()
parser.add_argument(
    "--input_csv",
    required=True,
    help="Path to labeled CSV (text,label) or (text,sentiment)"
)
args = parser.parse_args()

DATA_PATH = Path(args.input_csv).expanduser().resolve()
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = (BASE_DIR / "model").resolve()
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ------------------- Cleaner (align with app.py) -------------------
def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"<[^>]+>", " ", t)                 # remove HTML
    t = re.sub(r"http\S+|www\.\S+", " ", t)        # remove URLs
    t = re.sub(r"[^a-z\s]", " ", t)                # keep letters only
    t = re.sub(r"\s+", " ", t).strip()             # normalize spaces
    return t

# ------------------- Load & prepare -------------------
def load_and_prepare() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Input CSV not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Normalize to (text,label)
    if "label" not in df.columns and "sentiment" in df.columns:
        df = df.rename(columns={"sentiment": "label"})
    if "text" not in df.columns:
        if "review" in df.columns:
            df = df.rename(columns={"review": "text"})
        elif "Text" in df.columns:
            df = df.rename(columns={"Text": "text"})

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(
            f"CSV must contain columns: text,label (or text,sentiment). Found: {list(df.columns)}"
        )

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).fillna("")
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["positive", "negative", "neutral"])].copy()

    # Same cleaner as app.py
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    print("Class distribution:\n", df["label"].value_counts())
    return df

# ------------------- Train -------------------
def train(df: pd.DataFrame):
    X = df["clean_text"].values
    y = df["label"].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Word TF-IDF (1–2 grams); simple & strong for sentiment
    vec = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )
    Xtr = vec.fit_transform(X_tr)
    Xte = vec.transform(X_te)

    # Linear SVM + probability calibration
    base = LinearSVC(class_weight="balanced", random_state=42)
    # IMPORTANT: in your sklearn version the arg name is 'estimator', not 'base_estimator'
    clf = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5, n_jobs=1)  # n_jobs=1 avoids Windows socket issues
    clf.fit(Xtr, y_tr)

    # Evaluate
    yhat = clf.predict(Xte)
    print("\nAccuracy:", accuracy_score(y_te, yhat))
    print(classification_report(y_te, yhat, digits=3))

    # Save artifacts for app.py
    vec_path = MODEL_DIR / "tfidf_vectorizer.joblib"
    clf_path = MODEL_DIR / "svm_model.joblib"
    dump(vec, vec_path)
    dump(clf, clf_path)
    print("\nSaved model and vectorizer to:")
    print("  ", vec_path)
    print("  ", clf_path)

if __name__ == "__main__":
    print("Using dataset:", DATA_PATH)
    df = load_and_prepare()
    print(f"Loaded {len(df)} rows.")
    train(df)
