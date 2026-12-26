from pathlib import Path
import joblib

from src.preprocessing import preprocess_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python -m src.train_model")
    return joblib.load(MODEL_PATH)


def predict_sentiment(text, bundle=None):
    """Predict positive/negative sentiment and return the predicted-class probability."""
    if not str(text).strip():
        raise ValueError("Please enter some text.")
    if bundle is None:
        bundle = load_model()

    processed = preprocess_text(text)
    model = bundle["model"]
    prediction = model.predict([processed])[0]
    probabilities = model.predict_proba([processed])[0]
    class_probabilities = {
        str(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }
    return {
        "sentiment": str(prediction),
        "probability": class_probabilities[str(prediction)],
        "class_probabilities": class_probabilities,
        "processed_text": processed,
        "model_name": bundle["model_name"],
    }
