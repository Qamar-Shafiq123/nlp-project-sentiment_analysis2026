from pathlib import Path
import streamlit as st

from src.predict import predict_sentiment, load_model
from src.preprocessing import preprocessing_demo
from src.evaluation import load_metrics

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Sentiment Analysis NLP", page_icon="💬", layout="wide")
st.title("💬 Sentiment Analysis System")
st.write("Analyze an English review and classify it as positive or negative.")

if not (ROOT / "models" / "sentiment_model.joblib").exists():
    st.warning("No trained model found. Add the IMDb CSV, then run `python -m src.train_model`.")
    st.stop()

try:
    bundle = load_model()
except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()

st.caption(f"Active model: {bundle['model_name']}")
review = st.text_area(
    "Enter a review",
    placeholder="Example: I really enjoyed this movie. The acting was excellent!",
    height=140,
)

if st.button("Analyze sentiment", type="primary", disabled=not review.strip()):
    try:
        result = predict_sentiment(review, bundle)
        if result["sentiment"] == "positive":
            st.success("Predicted sentiment: POSITIVE 😊")
        else:
            st.error("Predicted sentiment: NEGATIVE ☹️")

        st.metric("Predicted-class probability", f"{result['probability'] * 100:.2f}%")
        st.caption("This probability is the model's estimate, not a guarantee of correctness.")

        with st.expander("View NLP preprocessing steps"):
            demo = preprocessing_demo(review)
            st.write("**Tokens:**", demo["tokens"])
            st.write("**After stopword removal:**", demo["without_stopwords"])
            st.write("**After stemming (demonstration):**", demo["stemmed"])
            st.write("**After lemmatization:**", demo["lemmatized"])
            st.write("**Text supplied to the model:**", result["processed_text"])
    except Exception as error:
        st.error(f"Prediction failed: {error}")

st.divider()
st.subheader("Model evaluation")
if (ROOT / "models" / "metrics.json").exists():
    metrics = load_metrics()
    st.write(
        f"Dataset rows: **{metrics['dataset_rows']:,}** | "
        f"Training rows: **{metrics['training_rows']:,}** | "
        f"Testing rows: **{metrics['testing_rows']:,}**"
    )
    for model_name, result in metrics["models"].items():
        with st.expander(model_name):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{result['accuracy'] * 100:.2f}%")
            c2.metric("Precision", f"{result['precision'] * 100:.2f}%")
            c3.metric("Recall", f"{result['recall'] * 100:.2f}%")
            c4.metric("F1-score", f"{result['f1_score'] * 100:.2f}%")
            st.write("Confusion matrix (rows = actual; columns = predicted)")
            st.write(result["confusion_matrix"])
else:
    st.info("Evaluation metrics will appear here after training.")
