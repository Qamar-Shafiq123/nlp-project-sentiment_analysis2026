import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocessing import preprocess_text

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "IMDB Dataset.csv"
MODEL_DIR = ROOT / "models"


def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\nDownload the IMDb CSV and place it in the dataset folder."
        )
    data = pd.read_csv(path)
    if not {"review", "sentiment"}.issubset(data.columns):
        raise ValueError("CSV must contain 'review' and 'sentiment' columns.")
    data = data[["review", "sentiment"]].dropna()
    data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()
    data = data[data["sentiment"].isin(["positive", "negative"])]
    data = data.drop_duplicates(subset=["review"])
    if data.empty:
        raise ValueError("No valid positive/negative rows were found.")
    print("Preprocessing reviews...")
    data["processed_review"] = data["review"].apply(preprocess_text)
    return data


def evaluate_model(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    return {
        "model_name": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, pos_label="positive", zero_division=0)),
        "recall": float(recall_score(y_test, predictions, pos_label="positive", zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, pos_label="positive", zero_division=0)),
        "confusion_matrix_labels": ["negative", "positive"],
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=["negative", "positive"]
        ).tolist(),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset(DATASET_PATH)

    x_train, x_test, y_train, y_test = train_test_split(
        data["processed_review"], data["sentiment"],
        test_size=0.20, random_state=42, stratify=data["sentiment"]
    )

    # Fit a separate TF-IDF vectorizer for each classifier, using training data only.
    models = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
            ("classifier", MultinomialNB()),
        ]),
    }

    results = {}
    best_name, best_model, best_f1 = None, None, -1.0

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(x_train, y_train)
        result = evaluate_model(name, model, x_test, y_test)
        results[name] = result
        print(
            f"Accuracy: {result['accuracy']:.4f} | "
            f"Precision: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"F1: {result['f1_score']:.4f}"
        )
        if result["f1_score"] > best_f1:
            best_name, best_model, best_f1 = name, model, result["f1_score"]

    joblib.dump(
        {"model": best_model, "model_name": best_name, "classes": list(best_model.classes_)},
        MODEL_DIR / "sentiment_model.joblib",
    )

    output = {
        "dataset_rows": int(len(data)),
        "training_rows": int(len(x_train)),
        "testing_rows": int(len(x_test)),
        "best_model": best_name,
        "models": results,
    }
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"\nBest model: {best_name}")
    print("Saved trained model and evaluation metrics in the models folder.")


if __name__ == "__main__":
    main()
