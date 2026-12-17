# Project Workflow

End-to-end architecture and execution flow of **LexiSense**.

---

## High-Level Pipeline

```mermaid
flowchart TD
    A["config.toml"] --> B["core/config.py (Pydantic Validation + Seed)"]
    B --> C["core/data_loader.py (TweetEval -> -1, 0, +1 CSVs)"]
    C --> D["core/data_validation.py (Schema & Label Checks)"]
    D --> E{"retrain == true OR model missing?"}
    E -- "Yes" --> F["core/train.py (Fit 6 Models on Train, Select on Val)"]
    E -- "No (default)" --> G["Load models/sentiment_pipeline.pkl"]
    F --> H["Save models/sentiment_pipeline.pkl & metadata"]
    F --> I["core/evaluate.py (Test Metrics, plots/, reports/)"]
    G --> I
    H --> J["core/predict.py"]
    J --> K["SentimentApp.py (Streamlit Dashboard)"]
```

---

## Step-by-Step Execution

### 1. Configuration (`core/config.py`)
- Reads `config.toml` via `tomllib` and validates all sections with **Pydantic**.
- Sets deterministic seeds (`random_seed = 42`) and creates `plots/`, `reports/`, `models/`, and `data/raw/` if missing.

### 2. Data Acquisition & Validation (`core/data_loader.py`, `core/data_validation.py`)
- Loads `cardiffnlp/tweet_eval` (`sentiment`) from Hugging Face (or local CSVs in `data/raw/` if already cached).
- Remaps dataset labels from `0 / 1 / 2` to **`-1` (Negative)**, **`0` (Neutral)**, and **`+1` (Positive)**.
- Checks for missing columns, NaN values, duplicates, and invalid label IDs, exporting `reports/dataset_summary.json`.

### 3. Preprocessing & Feature Engineering (`core/preprocessing.py`, `core/features.py`)
- `TextPreprocessor` applies lowercase conversion, URL/HTML removal, emoji demojization, and negation preservation.
- `build_vectorizer` transforms cleaned text into sparse TF-IDF or Bag-of-Words vectors (`ngram_range = [1, 2]`, `max_features = 30000`).
- Both steps are embedded directly inside the `scikit-learn` `Pipeline` so training and live predictions never diverge.

### 4. Training & Model Reuse (`core/train.py`, `core/pipeline.py`)
- When `retrain = false` (default) and `models/sentiment_pipeline.pkl` exists, training is skipped immediately.
- When `retrain = true` (or `--retrain` is passed), all 6 models are trained on `train` and benchmarked on `validation`:
  - `logistic_regression`, `naive_bayes`, `svm`, `random_forest`, `xgboost` (wrapped with `ZeroIndexedXGBClassifier` for `-1, 0, +1`), and `neural_network` (`MLPClassifier(64, 32)`).
- The configured model (`logistic_regression` by default) is saved to `models/sentiment_pipeline.pkl`.

### 5. Evaluation (`core/evaluate.py`)
- Scores on the held-out `test` split (`12,284` tweets) and saves figures in `plots/` and reports in `reports/`.

### 6. Live Inference & Dashboard (`core/predict.py`, `SentimentApp.py`)
- `SentimentApp.py` loads `models/sentiment_pipeline.pkl` once via `@st.cache_resource` (no retraining on app launch).
- Supports single-text scoring, class probability charts, bulk CSV sentiment analysis, session history, and CSV export.
