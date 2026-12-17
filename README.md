# **LexiSense: Multi-Model Text Classification & Sentiment Pipeline**

## Problem Statement

E-commerce companies and online platforms receive massive volumes of customer reviews, comments, and social media feedback every day. Manually reading and categorizing this text is slow, inconsistent, and impossible to scale.

This project delivers **Sentiment Analysis with a Deployed Dashboard**—an end-to-end NLP and text classification system that classifies text into **Positive (+1)**, **Neutral (0)**, and **Negative (-1)** sentiment and exposes real-time and batch analytics through an interactive **Streamlit** dashboard.

The main goals are:

* Accurately classify customer reviews and social text into **Positive (+1)**, **Neutral (0)**, and **Negative (-1)** sentiment
* Compare classical ML, ensemble, and neural network classifiers on **Accuracy**, **Precision**, **Recall**, and **Macro F1**
* Deploy a fast, interactive **Streamlit** dashboard useful for **e-commerce companies** to monitor product feedback, analyze batch CSVs, and export predictions

## Solution

To achieve this reliably, **LexiSense** combines modular NLP preprocessing, multi-model benchmarking, and a lightweight Streamlit frontend:

* **Unified NLP Pipeline (`sklearn.pipeline.Pipeline`)**: Bundles `TextPreprocessor`, `TfidfVectorizer`/`CountVectorizer`, and the selected classifier into one persisted artifact (`models/sentiment_pipeline.pkl`), guaranteeing identical text cleaning during training and live dashboard predictions.
* **Fast Model Reuse (`retrain = false`)**: Loads the saved trained model immediately on launch without retraining; only retrains if no model exists or `retrain = true` (or `--retrain` is passed).
* **Multi-Model Benchmarking**: Compares Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest, XGBoost, and Neural Network (`MLPClassifier`) on validation and held-out test splits.
* **Deployed Dashboard (`SentimentApp.py`)**: Interactive **Streamlit** + **Plotly** dashboard for single-review scoring, class probability visualization, bulk CSV upload for e-commerce feedback, and CSV export.

For detailed documentation, see:
* **[Project Info](docs/projectinfo.md)** — High-level overview and use cases
* **[How2Run](docs/How2Run.md)** — Local setup and execution
* **[Configuration Guide](docs/config_sample.md)** — Annotated `config.toml` setup
* **[Folder Structure](docs/folder_structure.md)** — Guide to every file and folder
* **[Workflow](docs/workflow.md)** — End-to-end ML and inference pipeline
* **[Streamlit Deployment](docs/streamlit_deployment.md)** — GitHub push to Streamlit Cloud deployment

## Data

The analysis uses the **TweetEval Sentiment** benchmark (`cardiffnlp/tweet_eval`, subset `sentiment`) with three classes:

* `-1` — **Negative**
* `0` — **Neutral**
* `+1` — **Positive**

The dataset provides fixed, leakage-free splits:

* **Train**: `45,615` tweets (`Negative`: 7,093 | `Neutral`: 20,673 | `Positive`: 17,849)
* **Validation**: `2,000` tweets
* **Test**: `12,284` tweets

## Data Collection & Validation

The dataset pipeline is implemented in `core/data_loader.py` and `core/data_validation.py`:

* Downloads `cardiffnlp/tweet_eval` (`sentiment`) from Hugging Face, maps labels to `-1, 0, +1`, and caches CSV copies in `data/raw/{train,validation,test}.csv`
* Validates required columns (`text`, `label`), missing values, duplicate records, and valid label IDs (`-1, 0, 1`)
* Exports dataset statistics to `reports/dataset_summary.json`

## Methodology

### 1. Text Preprocessing (`core/preprocessing.py`)

A `scikit-learn` compatible `TextPreprocessor` applies configurable transformations:

* Lowercase conversion
* URL and HTML tag removal
* Emoji demojization (`emoji` library)
* Optional stopword filtering with **negation preservation** (`not`, `never`, `no`, `n't`, etc.)

### 2. Feature Engineering (`core/features.py`)

Converts cleaned text into sparse numerical matrices using:

* **TF-IDF** (`TfidfVectorizer` with `max_features=30000`, `ngram_range=[1, 2]`, `sublinear_tf=True`)
* **Bag-of-Words** (`CountVectorizer`, selectable via `config.toml`)

### 3. Model Training & Selection (`core/train.py`)

Six classifiers are trained and compared using **Validation Macro F1** and **5-fold Cross-Validation**:

* **Logistic Regression** (`C=1.0`, `class_weight="balanced"`, `solver="lbfgs"`)
* **Multinomial Naive Bayes** (`alpha=1.0`)
* **Linear SVM** (`LinearSVC` with `class_weight="balanced"`, wrapped in 3-fold `CalibratedClassifierCV`)
* **Random Forest** (`n_estimators=100`, `max_depth=30`, `class_weight="balanced"`)
* **XGBoost** (`XGBClassifier`, `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`)
* **Neural Network** (`MLPClassifier`, `hidden_layer_sizes=(64, 32)`, `early_stopping=True`)

## Evaluation & Results

### Test Set Performance Summary

Evaluated on the held-out `12,284`-tweet test split (`reports/test_model_comparison.csv`):

| Algorithm | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) |
| --- | --- | --- | --- | --- | --- |
| `logistic_regression` | `0.5936` | `0.5855` | `0.6030` | `0.5905` | `0.5933` |
| `neural_network` | `0.5742` | `0.5759` | `0.5752` | `0.5588` | `0.5689` |
| `svm` | `0.5809` | `0.5871` | `0.5621` | `0.5528` | `0.5688` |
| `random_forest` | `0.5706` | `0.5741` | `0.5193` | `0.5318` | `0.5565` |
| `naive_bayes` | `0.5504` | `0.6078` | `0.5119` | `0.4725` | `0.4918` |
| `xgboost` | `0.5426` | `0.6538` | `0.4541` | `0.4166` | `0.4520` |

### Validation Model Comparison

<p align="center">
  <img src="plots/model_comparison.png" width="800"/>
</p>

### Test Set Metrics Comparison (Accuracy, Precision, Recall, F1)

<p align="center">
  <img src="plots/test_metrics_comparison.png" width="800"/>
</p>

### Test Set Confusion Matrices (All Models)

<p align="center">
  <img src="plots/confusion_matrices_all_models.png" width="800"/>
</p>

### Selected Model Confusion Matrix

<p align="center">
  <img src="plots/confusion_matrix.png" width="600"/>
</p>

## Repository Structure

```text
.
├── SentimentApp.py           # Streamlit dashboard
├── config.toml               # Central configuration (retrain = false by default)
├── requirements.txt          # Python dependencies
├── pyproject.toml            # Pytest configuration
├── core/                     # Modular ML pipeline (config, data, preprocessing, features, train, evaluate, predict, pipeline)
├── docs/                     # Documentation (How2Run, folder_structure, workflow, streamlit_deployment, config_sample, projectinfo)
├── data/raw/                 # Local dataset cache
├── models/                   # Persisted sklearn pipeline & metadata
├── plots/                    # Evaluation figures
├── reports/                  # Metrics, reports & misclassified samples
├── notebooks/                # Exploration notebooks (01–05)
└── tests/                    # Automated test suite
```

## Running the Project

See **[docs/How2Run.md](docs/How2Run.md)** for full instructions and **[docs/streamlit_deployment.md](docs/streamlit_deployment.md)** for cloud deployment, or launch directly:

```powershell
# Launch Streamlit dashboard (uses pre-trained model)
streamlit run SentimentApp.py

# Optional: re-run evaluation or force retrain
python -m core.pipeline --config config.toml

# Run test suite
pytest -v
```
