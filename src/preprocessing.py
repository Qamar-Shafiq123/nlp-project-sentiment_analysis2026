
import re

# Standard English stopwords.
# Negation words are intentionally preserved because they affect sentiment.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "am", "be", "been", "being", "to", "of", "in",
    "on", "at", "by", "for", "with", "and", "or",
    "but", "as", "if", "it", "its", "this", "that",
    "these", "those", "i", "you", "he", "she", "we",
    "they", "them", "my", "your", "his", "her", "our",
    "their", "me", "him", "us", "do", "does", "did",
    "have", "has", "had", "can", "could", "would",
    "should", "will", "shall", "may", "might", "must",
    "from", "so", "than", "then", "there", "here",
    "what", "which", "who", "whom", "when", "where",
    "why", "how"
}

def preprocess_text(text):
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()

    # Preserve common negative contractions.
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bn't\b", " not", text)

    # Remove punctuation, digits and special characters.
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenize using Python's built-in string processing.
    words = text.split()

    # Remove stopwords while preserving negation.
    words = [
        word for word in words
        if word not in STOP_WORDS or word in {"not", "no", "never"}
    ]

    return " ".join(words)


def preprocessing_demo(text):
    """
    Demonstrates the text preprocessing steps.
    Returns intermediate preprocessing results for the Streamlit UI.
    """
    if not isinstance(text, str):
        text = str(text)

    original = text
    lowercase = text.lower()

    # Expand common negative contractions.
    expanded = re.sub(r"\bwon't\b", "will not", lowercase)
    expanded = re.sub(r"\bcan't\b", "can not", expanded)
    expanded = re.sub(r"\bn't\b", " not", expanded)

    cleaned = re.sub(r"[^a-z\s]", " ", expanded)
    tokens = cleaned.split()

    filtered_tokens = [
        word for word in tokens
        if word not in STOP_WORDS or word in {"not", "no", "never"}
    ]

    return {
        "original": original,
        "lowercase": lowercase,
        "cleaned": cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "processed": " ".join(filtered_tokens)
    }
