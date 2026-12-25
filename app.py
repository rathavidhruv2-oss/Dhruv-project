"""Movie Review Sentiment Analyzer - Streamlit app (6 modules)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(page_title="Movie Review Sentiment Analyzer", layout="wide")

POS, NEG = "#2e9e5b", "#d64545"

if not core.artifacts_ready():
    st.error("Trained models not found. Run `python train.py` inside the `sentiment_app` folder first.")
    st.stop()


@st.cache_data
def get_json(name):
    return core.load_json(name)


@st.cache_resource
def get_logreg():
    return core.load_logreg()


@st.cache_resource
def get_lstm():
    return core.load_lstm()


stats = get_json("dataset_stats.json")
metrics = get_json("metrics.json")

EXAMPLES = {
    "Positive example": "An absolutely wonderful film. The acting was brilliant, the story was moving and I loved every minute of it.",
    "Negative example": "This movie was a complete waste of time. The plot was boring, the acting was terrible and I wouldn't recommend it.",
    "Mixed example": "The visuals were beautiful but the story was dull and the ending was disappointing.",
}

st.sidebar.title("Sentiment Analyzer")
page = st.sidebar.radio("Module", [
    "Dashboard", "Single Review Analysis", "ML Model (Logistic Regression)",
    "DL Model (LSTM)", "Model Comparison", "AI Explanation"])
st.sidebar.caption(f"Keras backend: {metrics.get('backend', '?')}")


def review_input(key):
    choice = st.selectbox("Load an example (optional)", ["-"] + list(EXAMPLES), key=f"ex_{key}")
    default = EXAMPLES.get(choice, "")
    return st.text_area("Enter a movie review", value=default, height=160, key=f"txt_{key}_{choice}")


def verdict(p_pos):
    label = "Positive" if p_pos >= 0.5 else "Negative"
    conf = p_pos if p_pos >= 0.5 else 1 - p_pos
    return label, conf


def gauge(p_pos, title):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p_pos * 100, number={"suffix": "%"},
        title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": POS if p_pos >= 0.5 else NEG},
               "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
    fig.update_layout(height=260, margin=dict(t=60, b=10, l=20, r=20))
    return fig


def show_result(name, p_pos):
    label, conf = verdict(p_pos)
    color = POS if label == "Positive" else NEG
    st.markdown(f"### {name}: <span style='color:{color}'>{label}</span> ({conf:.1%} confidence)",
                unsafe_allow_html=True)
    st.plotly_chart(gauge(p_pos, "Probability of positive sentiment"), use_container_width=True)


def contribution_chart(rows, title):
    df = pd.DataFrame(rows, columns=["word", "score"]).sort_values("score")
    df["direction"] = df["score"].apply(lambda s: "Positive" if s > 0 else "Negative")
    fig = px.bar(df, x="score", y="word", orientation="h", color="direction",
                 color_discrete_map={"Positive": POS, "Negative": NEG}, title=title)
    fig.update_layout(height=max(300, 32 * len(df) + 100), yaxis_title=None, xaxis_title="Influence on prediction")
    return fig


# ============================================================================ 1. Dashboard
if page == "Dashboard":
    st.title("Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total reviews (raw file)", f"{stats['total_raw']:,}")
    c2.metric("Unique reviews used", f"{stats['total_used']:,}", f"-{stats['duplicates_removed']} duplicates", delta_color="off")
    c3.metric("Positive", f"{stats['positive']:,}")
    c4.metric("Negative", f"{stats['negative']:,}")

    left, right = st.columns(2)
    with left:
        fig = px.pie(names=["Positive", "Negative"], values=[stats["positive"], stats["negative"]],
                     color=["Positive", "Negative"], color_discrete_map={"Positive": POS, "Negative": NEG},
                     hole=0.45, title="Sentiment distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(x=stats["words_sample"], nbins=50, title="Review length distribution (words, capped at 1000)",
                           labels={"x": "Words per review"})
        fig.update_layout(yaxis_title="Reviews")
        st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Average length {stats['avg_words']:.0f} words (median {stats['median_words']:.0f}, max {stats['max_words']:,}). "
               f"Positive avg {stats['words_by_class']['positive']:.0f} vs negative avg {stats['words_by_class']['negative']:.0f} words.")

    l2, r2 = st.columns(2)
    for col, name, color in ((l2, "positive", POS), (r2, "negative", NEG)):
        words = stats[f"top_words_{name}"]
        fig = px.bar(x=[c for _, c in words][::-1], y=[w for w, _ in words][::-1], orientation="h",
                     title=f"Top 20 words in {name} reviews", color_discrete_sequence=[color])
        fig.update_layout(xaxis_title="Count", yaxis_title=None, height=520)
        col.plotly_chart(fig, use_container_width=True)

# ============================================================================ 2. Single review
elif page == "Single Review Analysis":
    st.title("Single Review Analysis")
    st.write("Enter a review and both models will predict its sentiment.")
    text = review_input("single")
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter a review.")
        else:
            with st.spinner("Analyzing..."):
                p_lr = core.predict_logreg(get_logreg(), text)
                lstm, vocab = get_lstm()
                p_lstm = core.predict_lstm(lstm, vocab, text)
            a, b = st.columns(2)
            with a:
                show_result("Logistic Regression", p_lr)
            with b:
                show_result("LSTM", p_lstm)
            if (p_lr >= 0.5) != (p_lstm >= 0.5):
                st.info("The two models disagree on this review - it may be mixed or ambiguous.")
            else:
                st.success(f"Both models agree: {verdict(p_lr)[0]} sentiment.")

# ============================================================================ 3. ML model
elif page == "ML Model (Logistic Regression)":
    st.title("ML Model - Logistic Regression")
    st.write("TF-IDF features (unigrams + bigrams, NLTK-cleaned and lemmatized) fed to a scikit-learn Logistic Regression.")
    m = metrics["Logistic Regression"]
    c = st.columns(4)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1"]):
        col.metric(k.upper() if k == "f1" else k.capitalize(), f"{m[k]:.2%}")
    text = review_input("lr")
    if st.button("Predict with Logistic Regression", type="primary"):
        if text.strip():
            show_result("Logistic Regression", core.predict_logreg(get_logreg(), text))
        else:
            st.warning("Please enter a review.")
    with st.expander("Most influential words learned by the model"):
        b = get_logreg()
        names, coefs = b["vectorizer"].get_feature_names_out(), b["model"].coef_[0]
        order = coefs.argsort()
        top = [(names[i], float(coefs[i])) for i in list(order[:12]) + list(order[-12:])]
        st.plotly_chart(contribution_chart(top, "Strongest coefficients"), use_container_width=True)

# ============================================================================ 4. DL model
elif page == "DL Model (LSTM)":
    st.title("DL Model - LSTM")
    st.write("Embedding (64) -> Dropout -> LSTM (64) -> Dropout -> Sigmoid, built with Keras.")
    m = metrics["LSTM"]
    c = st.columns(4)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1"]):
        col.metric(k.upper() if k == "f1" else k.capitalize(), f"{m[k]:.2%}")
    text = review_input("lstm")
    if st.button("Predict with LSTM", type="primary"):
        if text.strip():
            lstm, vocab = get_lstm()
            show_result("LSTM", core.predict_lstm(lstm, vocab, text))
        else:
            st.warning("Please enter a review.")
    hist = m.get("history", {})
    if hist:
        epochs = list(range(1, len(hist["loss"]) + 1))
        fig = go.Figure()
        for k, name in (("accuracy", "Train accuracy"), ("val_accuracy", "Validation accuracy")):
            fig.add_scatter(x=epochs, y=hist[k], mode="lines+markers", name=name)
        fig.update_layout(title="Training history", xaxis_title="Epoch", yaxis_title="Accuracy")
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================ 5. Comparison
elif page == "Model Comparison":
    st.title("Model Comparison")
    names = ["Logistic Regression", "LSTM"]
    keys = ["accuracy", "precision", "recall", "f1"]
    table = pd.DataFrame({n: {k.upper() if k == "f1" else k.capitalize(): metrics[n][k] for k in keys} for n in names}).T
    table["Train time (s)"] = [metrics[n]["train_seconds"] for n in names]
    st.caption(f"Evaluated on a held-out test set of {metrics['test_size']:,} reviews.")
    st.dataframe(table.style.format({c: "{:.4f}" for c in table.columns[:-1]} | {"Train time (s)": "{:.1f}"}),
                 use_container_width=True)

    long = table.drop(columns="Train time (s)").reset_index(names="Model").melt("Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", text_auto=".3f", title="Metric comparison")
    fig.update_yaxes(range=[max(0, long["Score"].min() - 0.1), 1])
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(2)
    for col, n in zip(cols, names):
        cm = metrics[n]["confusion_matrix"]
        fig = px.imshow(cm, text_auto=True, x=["Negative", "Positive"], y=["Negative", "Positive"],
                        labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues", title=f"{n} - confusion matrix")
        col.plotly_chart(fig, use_container_width=True)

    best = table["F1"].idxmax()
    st.success(f"Best model by F1-score: **{best}** ({table.loc[best, 'F1']:.2%}).")

# ============================================================================ 6. Explanation
elif page == "AI Explanation":
    st.title("AI Explanation")
    st.write("See which words pushed each model toward a positive or negative verdict.")
    text = review_input("explain")
    if st.button("Explain", type="primary"):
        if not text.strip():
            st.warning("Please enter a review.")
        else:
            with st.spinner("Computing explanation..."):
                bundle = get_logreg()
                lstm, vocab = get_lstm()
                p_lr = core.predict_logreg(bundle, text)
                p_lstm = core.predict_lstm(lstm, vocab, text)
                lr_rows, cleaned = core.explain_logreg(bundle, text)
                lstm_rows = core.explain_lstm(lstm, vocab, text)

            label, conf = verdict(p_lr)
            pos_w = [w for w, s in lr_rows if s > 0][:4]
            neg_w = [w for w, s in lr_rows if s < 0][:4]
            summary = f"The review is classified as **{label}** ({conf:.0%} confidence) by Logistic Regression"
            if pos_w:
                summary += f". Words signalling positive sentiment: {', '.join(f'`{w}`' for w in pos_w)}"
            if neg_w:
                summary += f". Words signalling negative sentiment: {', '.join(f'`{w}`' for w in neg_w)}"
            lab2, conf2 = verdict(p_lstm)
            summary += f". The LSTM predicts **{lab2}** ({conf2:.0%})."
            if label != lab2:
                summary += " The models disagree, which usually indicates mixed or subtle wording."
            st.info(summary)

            a, b = st.columns(2)
            with a:
                if lr_rows:
                    st.plotly_chart(contribution_chart(lr_rows, "Logistic Regression - word contributions"),
                                    use_container_width=True)
                else:
                    st.write("No known words found in the review.")
            with b:
                if lstm_rows:
                    st.plotly_chart(contribution_chart(lstm_rows, "LSTM - word importance (occlusion)"),
                                    use_container_width=True)
                else:
                    st.write("No known words found in the review.")
            with st.expander("Text after NLTK preprocessing"):
                st.code(cleaned or "(empty)")
            st.caption("Logistic Regression: TF-IDF weight x learned coefficient. "
                       "LSTM: change in P(positive) when the word is removed.")
