# Project Info — LexiSense

## What Is This Project?

**LexiSense** is an end-to-end **NLP & Text Classification** application with a deployed **Streamlit** dashboard that classifies customer reviews, comments, and social media messages into three sentiment classes:

- **`-1` — Negative** (complaints, dissatisfaction, poor reviews)
- **`0` — Neutral** (factual statements, mixed or indifferent feedback)
- **`+1` — Positive** (praise, satisfaction, recommendations)

---

## Who Is It For?

- **E-commerce & D2C teams**: Quickly analyze product reviews or support feedback individually or in bulk CSV batches to measure customer satisfaction.
- **Data science & ML learners**: Explore a clean, modular, configuration-driven NLP pipeline that benchmarks six distinct model families on the same dataset without code duplication between training and inference.

---

## Key Capabilities

1. **Train Once, Deploy Anywhere**:
   - Pre-trained `models/sentiment_pipeline.pkl` bundles preprocessing, vectorization, and classification together.
   - `SentimentApp.py` loads the model once at startup (`retrain = false` by default) for instant predictions.
2. **Interactive Analytics Dashboard (`SentimentApp.py`)**:
   - **Single Prediction**: Test custom text or quick examples with interactive **Plotly** probability bars.
   - **Batch CSV Analysis**: Upload a review CSV, auto-classify all rows, view sentiment pie/bar charts, and download the scored CSV.
   - **History & Export**: Track predictions within the session and export results.
   - **Project Description & Benchmarks**: View model comparison tables, test metrics, and confusion matrices inside the app.
3. **Six Benchmarked Model Families**:
   - Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest, XGBoost, and a 2-hidden-layer Neural Network (`MLPClassifier(64, 32)`).

---

## Dataset & Performance Snapshot

Trained and evaluated on **TweetEval (`cardiffnlp/tweet_eval` / `sentiment`)**:
- **Train**: `45,615` samples | **Validation**: `2,000` samples | **Test**: `12,284` samples
- **Best Selected Model (`logistic_regression` + TF-IDF)**:
  - Validation Accuracy: `0.6645` | Validation Macro F1: `0.6433`
  - Test Accuracy: `0.5936` | Test Macro F1: `0.5905`

---

## Tech Stack

- **Language**: Python 3.11+
- **ML & NLP**: `scikit-learn`, `xgboost`, `emoji`, `datasets`, `pandas`, `numpy`
- **Config & Validation**: `tomllib`, `pydantic`
- **Dashboard & Plots**: `streamlit`, `plotly`, `matplotlib`, `seaborn`
- **Testing**: `pytest`
