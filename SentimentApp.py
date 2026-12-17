"""LexiSense — Multi-Model Text Classification & Sentiment Pipeline App."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import load_config
from core.predict import load_metadata, load_model, predict_batch, predict_sentiment

st.set_page_config(
    page_title="LexiSense",
    page_icon="📊",
    layout="wide",
)

COLOR_MAP = {
    "Negative": "#ef4444",
    "Neutral": "#94a3b8",
    "Positive": "#22c55e",
}

SAMPLE_TEXTS = {
    "Positive": "I LOVE this product!!! 😍 Fast delivery and amazing quality!",
    "Neutral": "The package arrived today at 2 PM as scheduled.",
    "Negative": "Terrible experience, the delivery was NOT good and support ignored me.",
}


@st.cache_resource
def get_model_and_metadata():
    model = load_model()
    metadata = load_metadata()
    return model, metadata


def _render_main_app(cfg, model, metadata, labels: list[str]) -> None:
    st.title("LexiSense — Multi-Model Text Classification & Sentiment Analyzer")
    st.markdown(
        "Analyze customer reviews, tweets, or product feedback into **Positive (+1)**, "
        "**Neutral (0)**, or **Negative (-1)** sentiment."
    )

    with st.sidebar:
        st.divider()
        st.header("Session Overview")
        total_preds = len(st.session_state.history)
        st.metric("Session Predictions", total_preds)

        if total_preds > 0:
            hist_df = pd.DataFrame(st.session_state.history)
            counts = hist_df["sentiment"].value_counts()
            for lbl in labels:
                st.metric(lbl, int(counts.get(lbl, 0)))

        st.divider()
        st.subheader("Active Model")
        st.json(
            {
                "algorithm": metadata.get("algorithm", cfg.model.algorithm),
                "feature_method": metadata.get("feature_method", cfg.features.method),
                "dataset": metadata.get("dataset", {}).get("name", cfg.dataset.name),
                "validation_f1_macro": metadata.get("validation_metrics", {}).get("f1_macro"),
            }
        )

    tab_single, tab_batch, tab_history = st.tabs(
        ["🔍 Single Prediction", "📁 Batch CSV Analysis", "🕒 History & Export"]
    )

    with tab_single:
        st.markdown("**Quick Examples:**")
        ex_cols = st.columns(3)
        for idx, (lbl, sample_txt) in enumerate(SAMPLE_TEXTS.items()):
            if ex_cols[idx].button(f"Try {lbl}", use_container_width=True):
                st.session_state["single_input_text"] = sample_txt

        col_input, col_prob = st.columns([1.2, 1])

        with col_input:
            st.subheader("📝 Enter Text")
            user_text = st.text_area(
                "Review, comment, or tweet:",
                value=st.session_state.get("single_input_text", ""),
                placeholder="I LOVE this product!!! 😍 But the delivery was NOT good.",
                height=140,
            )
            analyze_clicked = st.button(
                "🔎 Predict Sentiment", type="primary", use_container_width=True
            )

        if analyze_clicked:
            if not user_text.strip():
                st.warning("Please enter non-empty text.")
            else:
                result = predict_sentiment(user_text, model=model, labels=labels)
                st.session_state.history.insert(
                    0,
                    {
                        "text": result["text"],
                        "sentiment": result["sentiment"],
                        **result["probabilities"],
                    },
                )

                with col_input:
                    sentiment = result["sentiment"]
                    if sentiment == "Positive":
                        st.success(f"✅ Predicted Sentiment: **{sentiment} (+1)**")
                    elif sentiment == "Negative":
                        st.error(f"⚠️ Predicted Sentiment: **{sentiment} (-1)**")
                    else:
                        st.info(f"ℹ️ Predicted Sentiment: **{sentiment} (0)**")

                    st.caption(
                        "Probabilities reflect model-estimated class scores."
                    )

                with col_prob:
                    st.subheader("Class Probabilities")
                    probs = result["probabilities"]
                    fig = go.Figure(
                        go.Bar(
                            x=list(probs.keys()),
                            y=list(probs.values()),
                            marker_color=[COLOR_MAP.get(k, "#6366f1") for k in probs.keys()],
                            text=[f"{v:.1%}" for v in probs.values()],
                            textposition="auto",
                        )
                    )
                    fig.update_layout(
                        yaxis=dict(range=[0, 1], title="Probability"),
                        xaxis=dict(title="Sentiment Class"),
                        height=320,
                        margin=dict(t=20, b=20, l=20, r=20),
                    )
                    st.plotly_chart(fig, use_container_width=True)

    with tab_batch:
        if not cfg.dashboard.enable_batch_prediction:
            st.info("Batch prediction is disabled in config.toml.")
        else:
            st.subheader("Upload Reviews / Feedback CSV")
            uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
            if uploaded is not None:
                df = pd.read_csv(uploaded)
                st.write(f"Loaded {len(df)} rows.")
                text_col = st.selectbox("Select text column", options=list(df.columns))

                if st.button("Run Batch Prediction", type="primary"):
                    texts = df[text_col].fillna("").astype(str).tolist()
                    batch_results = predict_batch(texts, model=model, labels=labels)

                    out_df = df.copy()
                    out_df["predicted_sentiment"] = [r["sentiment"] for r in batch_results]
                    for lbl in labels:
                        out_df[f"prob_{lbl.lower()}"] = [
                            r["probabilities"].get(lbl, 0.0) for r in batch_results
                        ]

                    c1, c2 = st.columns(2)
                    with c1:
                        dist = out_df["predicted_sentiment"].value_counts().reset_index()
                        dist.columns = ["sentiment", "count"]
                        pie_fig = px.pie(
                            dist,
                            names="sentiment",
                            values="count",
                            color="sentiment",
                            color_discrete_map=COLOR_MAP,
                            title="Batch Sentiment Distribution",
                        )
                        st.plotly_chart(pie_fig, use_container_width=True)

                    with c2:
                        bar_fig = px.bar(
                            dist,
                            x="sentiment",
                            y="count",
                            color="sentiment",
                            color_discrete_map=COLOR_MAP,
                            title="Sentiment Counts",
                        )
                        st.plotly_chart(bar_fig, use_container_width=True)

                    st.dataframe(out_df.head(100), use_container_width=True)

                    if cfg.dashboard.enable_csv_download:
                        st.download_button(
                            label="Download Batch Results CSV",
                            data=out_df.to_csv(index=False).encode("utf-8"),
                            file_name="batch_sentiment_predictions.csv",
                            mime="text/csv",
                        )

    with tab_history:
        if not cfg.dashboard.enable_prediction_history:
            st.info("Prediction history is disabled in config.toml.")
        elif not st.session_state.history:
            st.info("No predictions recorded in this session yet.")
        else:
            hist_df = pd.DataFrame(st.session_state.history)
            st.subheader("Recent Predictions")
            st.dataframe(hist_df, use_container_width=True)

            if cfg.dashboard.enable_csv_download:
                st.download_button(
                    label="Export History CSV",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="sentiment_history.csv",
                    mime="text/csv",
                )

            if st.button("Clear History"):
                st.session_state.history = []
                st.rerun()


def _render_project_description(cfg) -> None:
    st.title("🔍 LexiSense — Project Description")

    st.header("🧠 Overview")
    st.markdown(
        """
        **LexiSense** is an NLP and text classification system designed for **e-commerce and social
        feedback monitoring**. It classifies text into **Negative (-1)**, **Neutral (0)**, and
        **Positive (+1)** sentiment using a unified `scikit-learn` pipeline deployed on Streamlit.
        """
    )

    st.subheader("🚀 Machine Learning Pipeline")
    st.markdown(
        """
        - **Dataset**: `cardiffnlp/tweet_eval` (`sentiment` subset) — Train (`45,615`), Validation (`2,000`), Test (`12,284`).
        - **Preprocessing**: Lowercase conversion, URL/HTML cleanup, emoji demojization, and negation preservation.
        - **Features**: TF-IDF (unigrams + bigrams, `max_features=30000`).
        - **Models Compared**: Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest, XGBoost, and Neural Network (`MLPClassifier(64, 32)`).
        """
    )

    test_comp_path = cfg.reports_path / "test_model_comparison.csv"
    if test_comp_path.exists():
        st.subheader("📊 Test Set Model Comparison")
        st.dataframe(pd.read_csv(test_comp_path), use_container_width=True)

    report_path = cfg.reports_path / "classification_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        st.subheader("📈 Selected Model Test Performance")
        metrics = report.get("summary_metrics", {})
        m_cols = st.columns(len(metrics))
        for idx, (k, v) in enumerate(metrics.items()):
            m_cols[idx].metric(k.replace("_", " ").title(), f"{v:.4f}")

    test_metrics_fig = cfg.plots_path / "test_metrics_comparison.png"
    cm_all_fig = cfg.plots_path / "confusion_matrices_all_models.png"
    if test_metrics_fig.exists():
        st.image(
            str(test_metrics_fig),
            caption="Test Set Accuracy, Precision, Recall & F1 (All Models)",
            use_container_width=True,
        )
    if cm_all_fig.exists():
        st.image(
            str(cm_all_fig),
            caption="Test Set Confusion Matrices (All Models)",
            use_container_width=True,
        )

    cm_path = cfg.plots_path / "confusion_matrix.png"
    comp_fig_path = cfg.plots_path / "model_comparison.png"
    if cm_path.exists() or comp_fig_path.exists():
        fig_cols = st.columns(2)
        if cm_path.exists():
            fig_cols[0].image(
                str(cm_path), caption="Selected Model Confusion Matrix", use_container_width=True
            )
        if comp_fig_path.exists():
            fig_cols[1].image(
                str(comp_fig_path), caption="Validation Model Comparison", use_container_width=True
            )

    st.markdown("---")


def _render_author_page() -> None:
    st.header("👨‍💻 About the Author")
    st.markdown(
        """
        This app was created by **[Ayushman Anupam](https://github.com/AyushmanGHub)**,
        focusing on practical Machine Learning, NLP, and quantitative systems.
        """
    )

    st.subheader("📂 Resources")
    st.markdown(
        """
        - 🔗 **[GitHub: AyushmanGHub](https://github.com/AyushmanGHub)**
        - 📊 **Dataset**: [cardiffnlp/tweet_eval on Hugging Face](https://huggingface.co/datasets/cardiffnlp/tweet_eval)
        """
    )

    st.subheader("📬 Connect with Me")
    st.markdown(
        """
        💼 **[LinkedIn: Ayushman Anupam](https://www.linkedin.com/in/ayushman-anupam/)**  
        Feel free to reach out and share your thoughts or ideas!
        """
    )
    st.markdown("---")


def main() -> None:
    cfg = load_config(create_dirs=False, apply_seed=False)

    if "history" not in st.session_state:
        st.session_state.history = []

    st.sidebar.title("Navigation")
    selection = st.sidebar.radio(
        "Go to",
        ["LexiSense App", "Project Description", "Author"],
    )

    if selection == "LexiSense App":
        try:
            model, metadata = get_model_and_metadata()
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.info(
                "Run `python -m core.pipeline --config config.toml` in your terminal to train the model."
            )
            st.stop()
        labels = metadata.get("labels", cfg.dataset.labels)
        _render_main_app(cfg, model, metadata, labels)
    elif selection == "Project Description":
        _render_project_description(cfg)
    else:
        _render_author_page()


if __name__ == "__main__":
    main()
