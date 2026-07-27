"""
trainmodel.py
--------------
College FAQ Chatbot - Model Training Script

This script trains a text classification model that reads a student's
question, predicts the *intent* behind it (e.g. timing, admission, fees,
library, exam, hostel, placement, sports, contact, greeting, thanks, bye)
and maps that intent to a ready-made answer.

Pipeline used:
    1. Load dataset.csv (question, intent, answer)
    2. Convert questions into numeric vectors using TF-IDF
    3. Train a Logistic Regression classifier on (TF-IDF vectors -> intent)
    4. Evaluate the model on a held-out test split
    5. Save a confusion matrix chart (matplotlib) for the report
    6. Save the trained vectorizer + classifier + intent->answer map
       into model.pkl so app.py can load it instantly (no retraining needed)

Run:
    python trainmodel.py
"""

import pickle
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe headless backend for saving charts
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

DATA_FILE = "dataset.csv"
MODEL_FILE = "model.pkl"
CHART_FILE = "confusion_matrix.png"


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["question", "intent", "answer"])
    return df


def build_intent_answer_map(df):
    """Each intent maps to its (first) canned answer."""
    mapping = {}
    for intent, group in df.groupby("intent"):
        mapping[intent] = group["answer"].iloc[0]
    return mapping


def train():
    print("Loading dataset...")
    df = load_data(DATA_FILE)
    print(f"Total samples: {len(df)}  |  Intents: {df['intent'].nunique()}")

    X = df["question"].astype(str)
    y = df["intent"].astype(str)

    # Small dataset -> keep a modest test split so every intent still
    # has training examples.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=None
    )

    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 1))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression classifier...")
    clf = LogisticRegression(max_iter=1000, C=10)
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc * 100:.2f}%")

    # Save a confusion matrix image (useful for the project report)
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=90, colorbar=False, cmap="Blues")
    ax.set_title(f"College FAQ Chatbot - Confusion Matrix (Accuracy: {acc*100:.1f}%)")
    plt.tight_layout()
    plt.savefig(CHART_FILE, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix chart to {CHART_FILE}")

    # Re-train on the FULL dataset before saving, so the deployed chatbot
    # benefits from every example (common practice for small FAQ datasets).
    print("Refitting on full dataset for deployment...")
    X_full_vec = vectorizer.fit_transform(X)
    clf.fit(X_full_vec, y)

    intent_answer_map = build_intent_answer_map(df)

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(
            {
                "vectorizer": vectorizer,
                "classifier": clf,
                "intent_answers": intent_answer_map,
            },
            f,
        )
    print(f"Model saved to {MODEL_FILE}")


if __name__ == "__main__":
    train()
