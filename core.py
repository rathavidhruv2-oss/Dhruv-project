"""Shared helpers: paths, Keras backend selection, text preprocessing, model loading."""
import json
import os
import re
from pathlib import Path

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "IMDB Dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MAX_VOCAB = 20000
MAX_LEN = 200
PAD, OOV = 0, 1


def configure_keras_backend():
    """Use TensorFlow when it can be imported, otherwise fall back to the PyTorch backend."""
    if "KERAS_BACKEND" in os.environ:
        return
    try:
        import tensorflow  # noqa: F401
        os.environ["KERAS_BACKEND"] = "tensorflow"
    except Exception:
        os.environ["KERAS_BACKEND"] = "torch"


# ----------------------------------------------------------------------------- NLP
import nltk  # noqa: E402

for _pkg, _path in (("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")):
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402

_NEGATIONS = {"no", "nor", "not", "never", "don", "didn", "doesn", "isn", "wasn", "weren",
              "aren", "couldn", "wouldn", "shouldn", "hadn", "hasn", "haven", "won", "ain",
              "against", "but", "very", "too", "most", "more", "few", "only"}
STOP_WORDS = set(stopwords.words("english")) - _NEGATIONS
_lemmatizer = WordNetLemmatizer()
_HTML = re.compile(r"<[^>]+>")
_CONTRACTION = re.compile(r"n't\b")
_NON_ALPHA = re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """Remove HTML, expand n't, lowercase, strip non-letters/stopwords and lemmatize."""
    text = _HTML.sub(" ", str(text)).lower()
    text = _CONTRACTION.sub(" not", text)
    text = _NON_ALPHA.sub(" ", text)
    tokens = [_lemmatizer.lemmatize(t) for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


def encode(texts, vocab, max_len=MAX_LEN):
    """Turn cleaned texts into padded integer sequences (pre-padding keeps the end of the review)."""
    out = np.zeros((len(texts), max_len), dtype="int64")
    for i, t in enumerate(texts):
        ids = [vocab.get(w, OOV) for w in t.split()][-max_len:]
        if ids:
            out[i, -len(ids):] = ids
    return out


# ----------------------------------------------------------------------------- Loading
def artifacts_ready() -> bool:
    return all((MODEL_DIR / f).exists() for f in
               ("logreg.joblib", "lstm.keras", "vocab.json", "metrics.json", "dataset_stats.json"))


def load_json(name):
    with open(MODEL_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_logreg():
    return joblib.load(MODEL_DIR / "logreg.joblib")  # dict: vectorizer, model


def load_lstm():
    configure_keras_backend()
    import keras
    model = keras.models.load_model(MODEL_DIR / "lstm.keras")
    vocab = load_json("vocab.json")
    return model, vocab


# ----------------------------------------------------------------------------- Prediction
def predict_logreg(bundle, text):
    cleaned = clean_text(text)
    p_pos = float(bundle["model"].predict_proba(bundle["vectorizer"].transform([cleaned]))[0, 1])
    return p_pos


def predict_lstm(model, vocab, text):
    cleaned = clean_text(text)
    x = encode([cleaned], vocab)
    return float(np.asarray(model.predict(x, verbose=0)).ravel()[0])


def lstm_probs_batch(model, vocab, cleaned_texts):
    x = encode(cleaned_texts, vocab)
    return np.asarray(model.predict(x, verbose=0, batch_size=128)).ravel()


# ----------------------------------------------------------------------------- Explanation
def explain_logreg(bundle, text, top_k=10):
    """Per-word contribution (tf-idf value * coefficient) for the logistic regression model."""
    vec, model = bundle["vectorizer"], bundle["model"]
    cleaned = clean_text(text)
    X = vec.transform([cleaned])
    names = vec.get_feature_names_out()
    coefs = model.coef_[0]
    idx = X.nonzero()[1]
    rows = [(names[i], float(X[0, i] * coefs[i])) for i in idx]
    rows.sort(key=lambda r: abs(r[1]), reverse=True)
    return rows[:top_k], cleaned


def explain_lstm(model, vocab, text, top_k=10):
    """Occlusion importance: drop each word and measure the change in P(positive)."""
    tokens = clean_text(text).split()
    if not tokens:
        return []
    tokens = tokens[-MAX_LEN:]
    variants = [" ".join(tokens)] + [" ".join(tokens[:i] + tokens[i + 1:]) for i in range(len(tokens))]
    probs = lstm_probs_batch(model, vocab, variants)
    base = probs[0]
    scores = {}
    for tok, p in zip(tokens, probs[1:]):
        delta = float(base - p)  # positive => word pushes towards "positive"
        if abs(delta) > abs(scores.get(tok, 0.0)):
            scores[tok] = delta
    rows = sorted(scores.items(), key=lambda r: abs(r[1]), reverse=True)
    return rows[:top_k]
