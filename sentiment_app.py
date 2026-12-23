import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


SAMPLE_REVIEWS = [
    ("This phone is amazing and the camera is excellent", 1),
    ("Great battery life and a bright beautiful screen", 1),
    ("I love this product, it works perfectly", 1),
    ("Excellent quality and fast delivery", 1),
    ("The headphones sound fantastic", 1),
    ("Very comfortable and easy to use", 1),
    ("Worth every penny, highly recommended", 1),
    ("Best purchase I have made this year", 1),
    ("Fast, reliable, and surprisingly powerful", 1),
    ("Beautiful design and great value", 1),
    ("It stopped working after two days", 0),
    ("Terrible quality and completely useless", 0),
    ("The battery drains very quickly", 0),
    ("Poor build quality and bad customer service", 0),
    ("I am disappointed with this purchase", 0),
    ("It arrived damaged and did not work", 0),
    ("Very slow and frustrating to use", 0),
    ("Not worth the money, I want a refund", 0),
    ("The screen broke within a week", 0),
    ("Awful experience, never buying again", 0),
]


def clean_text(text: str) -> str:
    """Normalize review text before vectorizing it."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def load_data(csv_path: str | None = None) -> pd.DataFrame:
    if csv_path:
        data = pd.read_csv(csv_path)
        if "review" not in data.columns:
            raise ValueError("CSV must contain a 'review' column")
        if "sentiment" not in data.columns:
            raise ValueError("CSV must contain a 'sentiment' column")
    else:
        data = pd.DataFrame(SAMPLE_REVIEWS, columns=["review", "sentiment"])

    data = data[["review", "sentiment"]].dropna().copy()
    data["clean_review"] = data["review"].map(clean_text)

    if data["sentiment"].dtype == "object":
        data["sentiment"] = data["sentiment"].str.lower().str.strip().map(
            {"positive": 1, "negative": 0, "pos": 1, "neg": 0}
        )

    data["sentiment"] = pd.to_numeric(data["sentiment"], errors="coerce")
    data = data.dropna(subset=["sentiment", "clean_review"])
    data = data[data["clean_review"] != ""]
    data["sentiment"] = data["sentiment"].astype(int)

    if data["sentiment"].nunique() != 2:
        raise ValueError("Data must contain both positive and negative reviews")
    return data


def train(data: pd.DataFrame, model_path: str) -> tuple[Pipeline, dict]:
    X = data["clean_review"]
    y = data["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
    }

    joblib.dump(model, model_path)
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["Negative", "Positive"]))
    return model, metrics


def predict(model: Pipeline, reviews: list[str]) -> list[str]:
    cleaned = [clean_text(review) for review in reviews]
    labels = model.predict(cleaned)
    return ["Positive" if int(label) == 1 else "Negative" for label in labels]


def main() -> None:
    parser = argparse.ArgumentParser(description="Product review sentiment classifier")
    parser.add_argument("--csv", help="Optional CSV with review and sentiment columns")
    parser.add_argument("--model", default="sentiment_model.joblib", help="Model output path")
    args = parser.parse_args()

    data = load_data(args.csv)
    model, metrics = train(data, args.model)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1-score: {metrics['f1_score']:.4f}")

    print("\nExample predictions:")
    examples = [
        "The product is excellent and arrived quickly",
        "Terrible quality, it stopped working immediately",
        "The item is okay, but nothing special",
    ]
    for review, sentiment in zip(examples, predict(model, examples)):
        print(f"- {sentiment}: {review}")


if __name__ == "__main__":
    main()
