"""Train Logistic Regression + LSTM on the IMDB dataset and save models and metrics.

Usage:  python train.py [--epochs 4] [--sample N]
"""
import argparse
import json
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

import core


def metrics_dict(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--sample", type=int, default=0, help="use only N rows (quick test)")
    args = ap.parse_args()

    df_raw = pd.read_csv(core.DATA_PATH)
    raw_len = len(df_raw)
    df = df_raw.drop_duplicates().reset_index(drop=True)
    if args.sample:
        df = df.sample(args.sample, random_state=42).reset_index(drop=True)
    df["label"] = (df["sentiment"] == "positive").astype(int)
    df["words"] = df["review"].str.split().str.len()

    # ---- dataset statistics for the dashboard (computed on the raw file)
    stats = {
        "total_raw": int(raw_len),
        "duplicates_removed": int(raw_len - len(df_raw.drop_duplicates())),
        "total_used": int(len(df)),
        "positive": int(df["label"].sum()),
        "negative": int((1 - df["label"]).sum()),
        "avg_words": float(df["words"].mean()),
        "median_words": float(df["words"].median()),
        "max_words": int(df["words"].max()),
        "words_sample": df["words"].clip(upper=1000).sample(min(5000, len(df)), random_state=1).tolist(),
        "words_by_class": {
            "positive": float(df.loc[df.label == 1, "words"].mean()),
            "negative": float(df.loc[df.label == 0, "words"].mean()),
        },
    }

    print("Cleaning text ...")
    t0 = time.time()
    df["clean"] = df["review"].map(core.clean_text)
    print(f"  done in {time.time() - t0:.0f}s")

    # top words per class for the dashboard
    for name, lab in (("positive", 1), ("negative", 0)):
        c = Counter(w for t in df.loc[df.label == lab, "clean"] for w in t.split())
        stats[f"top_words_{name}"] = c.most_common(20)

    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    y_train, y_test = train_df["label"].values, test_df["label"].values

    # ---- Logistic Regression
    print("Training Logistic Regression ...")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=150000, sublinear_tf=True)
    Xtr = vec.fit_transform(train_df["clean"])
    Xte = vec.transform(test_df["clean"])
    lr = LogisticRegression(C=4.0, max_iter=1000, solver="liblinear")
    t0 = time.time()
    lr.fit(Xtr, y_train)
    lr_train_time = time.time() - t0
    lr_metrics = metrics_dict(y_test, lr.predict(Xte))
    lr_metrics["train_seconds"] = lr_train_time
    print("  LR:", {k: round(v, 4) for k, v in lr_metrics.items() if isinstance(v, float)})
    joblib.dump({"vectorizer": vec, "model": lr}, core.MODEL_DIR / "logreg.joblib")

    # ---- LSTM
    core.configure_keras_backend()
    import keras
    from keras import layers

    print(f"Training LSTM (backend: {keras.backend.backend()}) ...")
    counts = Counter(w for t in train_df["clean"] for w in t.split())
    vocab = {w: i + 2 for i, (w, _) in enumerate(counts.most_common(core.MAX_VOCAB - 2))}
    Xtr_seq = core.encode(train_df["clean"].tolist(), vocab)
    Xte_seq = core.encode(test_df["clean"].tolist(), vocab)

    keras.utils.set_random_seed(42)
    model = keras.Sequential([
        layers.Input(shape=(core.MAX_LEN,)),
        layers.Embedding(core.MAX_VOCAB, 64),
        layers.SpatialDropout1D(0.2) if hasattr(layers, "SpatialDropout1D") else layers.Dropout(0.2),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    hist = model.fit(Xtr_seq, y_train, validation_split=0.1, epochs=args.epochs, batch_size=128, verbose=2)
    lstm_train_time = time.time() - t0
    pred = (np.asarray(model.predict(Xte_seq, verbose=0, batch_size=256)).ravel() >= 0.5).astype(int)
    lstm_metrics = metrics_dict(y_test, pred)
    lstm_metrics["train_seconds"] = lstm_train_time
    lstm_metrics["history"] = {k: [float(x) for x in v] for k, v in hist.history.items()}
    print("  LSTM:", {k: round(v, 4) for k, v in lstm_metrics.items() if isinstance(v, float)})
    model.save(core.MODEL_DIR / "lstm.keras")

    with open(core.MODEL_DIR / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f)
    with open(core.MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"Logistic Regression": lr_metrics, "LSTM": lstm_metrics,
                   "test_size": int(len(test_df)), "backend": keras.backend.backend()}, f)
    with open(core.MODEL_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f)
    print("Saved artifacts to", core.MODEL_DIR)


if __name__ == "__main__":
    main()
