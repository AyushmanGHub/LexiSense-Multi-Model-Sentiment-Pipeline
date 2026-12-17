# Folder Structure

Overview of every directory and file in the **LexiSense** (`LexiSense-Multi-Model-Sentiment-Pipeline`) repository and its role.

```text
.
├── SentimentApp.py                       # Streamlit dashboard
├── config.toml                           # Central configuration (retrain = false by default)
├── requirements.txt                      # Python dependencies
├── pyproject.toml                        # Pytest configuration
├── README.md                             # Main project overview & results
├── .gitignore                            # Git ignore rules (keeps models/, plots/, reports/)
├── core/                                 # Modular ML pipeline
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── pipeline.py
├── docs/                                 # Project documentation
│   ├── How2Run.md
│   ├── folder_structure.md
│   ├── workflow.md
│   ├── streamlit_deployment.md
│   ├── config_sample.md
│   └── projectinfo.md
├── data/
│   └── raw/                              # Local dataset cache (train/validation/test CSVs)
├── models/
│   ├── sentiment_pipeline.pkl            # Persisted sklearn pipeline
│   └── model_metadata.json               # Active model metadata
├── plots/                                # Evaluation figures (.png)
├── reports/                              # Metrics, classification reports & misclassified samples
├── notebooks/                            # Exploration notebooks (01–05)
└── tests/                                # Automated test suite (pytest)
```

---

## Root Files

| Path | Purpose |
| --- | --- |
| `SentimentApp.py` | Main Streamlit web application (`LexiSense App`, `Project Description`, and `Author` pages). |
| `config.toml` | Central configuration controlling dataset, preprocessing, features, model parameters, `retrain` flag, and dashboard settings. |
| `requirements.txt` | Python dependencies required for training, evaluation, testing, and Streamlit deployment. |
| `pyproject.toml` | Project metadata and `pytest` configuration. |
| `README.md` | Main project overview, problem statement, methodology, benchmark results, and plots. |
| `.gitignore` | Excludes cache/IDE files and raw CSV downloads while keeping `models/`, `plots/`, and `reports/` tracked for deployment. |

---

## Directories

### `core/` — Core ML Package
| File | Responsibility |
| --- | --- |
| `core/__init__.py` | Marks `core` as a Python package and exposes version metadata. |
| `core/config.py` | Loads `config.toml`, validates all fields with Pydantic, sets deterministic seeds, and resolves paths. |
| `core/data_loader.py` | Downloads `cardiffnlp/tweet_eval` (`sentiment`) from Hugging Face, maps labels to `-1, 0, +1`, and caches CSVs. |
| `core/data_validation.py` | Validates schema, missing values, duplicates, and label IDs; writes `reports/dataset_summary.json`. |
| `core/preprocessing.py` | Implements `clean_text` and the `TextPreprocessor` scikit-learn transformer (URLs, HTML, emojis, negation preservation). |
| `core/features.py` | Builds `TfidfVectorizer` or `CountVectorizer` from `[features]` in `config.toml`. |
| `core/train.py` | Trains and compares 6 models (`logistic_regression`, `naive_bayes`, `svm`, `random_forest`, `xgboost`, `neural_network`) and persists the selected pipeline. |
| `core/evaluate.py` | Evaluates on the test split and generates confusion matrices, metric comparison plots, classification report, top features, and misclassified samples. |
| `core/predict.py` | Reusable inference module (`load_model`, `load_metadata`, `predict_sentiment`, `predict_batch`, `get_probabilities`). |
| `core/pipeline.py` | CLI entrypoint (`python -m core.pipeline`) orchestrating the pipeline and respecting `retrain = false`. |

### `models/` — Saved Model Artifacts
| File | Responsibility |
| --- | --- |
| `models/sentiment_pipeline.pkl` | Persisted end-to-end `scikit-learn` pipeline (preprocessing + vectorizer + classifier) loaded by `SentimentApp.py`. |
| `models/model_metadata.json` | Metadata about the active model (algorithm, labels `[-1, 0, 1]`, validation metrics, training timestamp). |

### `plots/` — Generated Figures
| File | Responsibility |
| --- | --- |
| `plots/model_comparison.png` | Validation Accuracy and Macro F1 comparison across all 6 models. |
| `plots/test_metrics_comparison.png` | Test set Accuracy, Precision, Recall, and Macro F1 comparison across all 6 models. |
| `plots/confusion_matrices_all_models.png` | 2×3 grid of test confusion matrices for all 6 models. |
| `plots/confusion_matrix.png` | Test confusion matrix for the selected model (`logistic_regression`). |

### `reports/` — Metrics & Analysis Exports
| File | Responsibility |
| --- | --- |
| `reports/dataset_summary.json` | Row counts, duplicate checks, text length stats, and class distributions per split. |
| `reports/model_comparison.csv` | Validation metrics and training times for all 6 candidate models. |
| `reports/test_model_comparison.csv` | Test set metrics (`accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `f1_weighted`) for all 6 models. |
| `reports/classification_report.json` | Per-class precision, recall, and F1 scores on the test set. |
| `reports/top_features.json` | Top influential n-grams per sentiment class. |
| `reports/misclassified_samples.csv` | Sample test predictions where predicted label differed from actual label. |
| `reports/training_summary.json` | High-level summary of the latest pipeline execution. |

### `data/raw/` — Local Dataset Cache
- `train.csv` (`45,615` rows), `validation.csv` (`2,000` rows), `test.csv` (`12,284` rows) with `-1, 0, +1` labels (gitignored; auto-downloaded if missing).

### `notebooks/` — Exploration & Experimentation
- `01_dataset_exploration.ipynb` through `05_model_evaluation.ipynb` for interactive EDA, preprocessing inspection, feature tests, and error analysis.

### `tests/` — Automated Test Suite
- `test_config.py`, `test_data.py`, `test_preprocessing.py`, and `test_model.py` (`23` unit & integration tests).

### `docs/` — Project Documentation
- `How2Run.md`, `folder_structure.md`, `workflow.md`, `streamlit_deployment.md`, `config_sample.md`, and `projectinfo.md`.
