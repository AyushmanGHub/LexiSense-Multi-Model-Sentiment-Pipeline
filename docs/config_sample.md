# Configuration Guide (`config.toml`)

Reference and sample setup for `config.toml`, which controls the entire **LexiSense** pipeline without editing source code.

---

## Annotated Sample `config.toml`

```toml
[project]
name = "LexiSense: Multi-Model Text Classification & Sentiment Pipeline"
version = "1.0.0"
random_seed = 42          # Ensures reproducible splits, shuffling, and model initialization
plots_dir = "plots"       # Where PNG visualizations are saved
reports_dir = "reports"   # Where CSV/JSON metrics and summaries are saved
model_dir = "models"      # Where sentiment_pipeline.pkl and model_metadata.json live

[dataset]
source = "huggingface"    # "huggingface" or "csv" (local CSV files in data_dir)
name = "cardiffnlp/tweet_eval"
subset = "sentiment"
train_split = "train"
validation_split = "validation"
test_split = "test"
text_column = "text"
label_column = "label"
label_ids = [-1, 0, 1]    # -1: Negative, 0: Neutral, +1: Positive
labels = ["Negative", "Neutral", "Positive"]
save_local = true         # Caches downloaded splits into data_dir
data_dir = "data/raw"

[preprocessing]
lowercase = true
remove_urls = true
remove_html = true
remove_mentions = false   # Keep @mentions by default; set true to strip @user tokens
remove_hashtags = false   # Keep #hashtags by default; set true to strip #tag tokens
remove_punctuation = false
remove_stopwords = false
preserve_negation = true  # Keeps "not", "never", "no", etc. even if remove_stopwords = true
handle_emojis = true      # Converts emojis into descriptive text tokens
min_token_length = 1

[features]
method = "tfidf"          # "tfidf" or "bow"

[features.tfidf]
max_features = 30000      # Vocabulary cap
ngram_range = [1, 2]      # [min_n, max_n] — unigrams + bigrams
min_df = 2                # Ignore tokens appearing in fewer than 2 documents
max_df = 0.95             # Ignore tokens appearing in >95% of documents
sublinear_tf = true
use_idf = true

[features.bow]
max_features = 30000
ngram_range = [1, 2]
min_df = 2
max_df = 0.95

[model]
# Choose one of:
# "logistic_regression", "naive_bayes", "svm", "random_forest", "xgboost", "neural_network"
algorithm = "logistic_regression"

[model.logistic_regression]
C = 1.0
max_iter = 1000
class_weight = "balanced" # Or omit/remove for unweighted accuracy-focused fit
solver = "lbfgs"

[model.naive_bayes]
alpha = 1.0

[model.svm]
C = 1.0
class_weight = "balanced"

[model.random_forest]
n_estimators = 100
max_depth = 30
class_weight = "balanced"

[model.xgboost]
n_estimators = 100
max_depth = 6
learning_rate = 0.1

[model.neural_network]
hidden_layer_sizes = [64, 32]
max_iter = 20
early_stopping = true
batch_size = 256

[training]
retrain = false           # false = reuse saved model if present; true = always retrain
cross_validation = true
cv_folds = 5
tune_hyperparameters = false
scoring = "f1_macro"      # "f1_macro", "accuracy", or "f1_weighted"
model_selection = "validation"

[evaluation]
metrics = ["accuracy", "precision", "recall", "f1", "f1_macro"]
save_confusion_matrix = true
save_classification_report = true
save_misclassified_samples = true

[dashboard]
host = "127.0.0.1"
port = 8501
theme = "dark"
enable_batch_prediction = true
enable_prediction_history = true
enable_csv_download = true

[logging]
level = "INFO"
save_logs = false         # false = console output only; true = also write logs/training.log
log_dir = "logs"
```

---

## Common Recipes

### 1. Switch Active Model (e.g. to Neural Network or SVM)
1. Set `algorithm = "neural_network"` (or `"svm"`, `"xgboost"`, `"random_forest"`, `"naive_bayes"`) under `[model]`.
2. Run with `--retrain`:
   ```powershell
   python -m core.pipeline --config config.toml --retrain
   ```

### 2. Switch Feature Extractor to Bag-of-Words
1. Set `method = "bow"` under `[features]`.
2. Run `python -m core.pipeline --config config.toml --retrain`.

### 3. Use Your Own Local CSV Dataset
1. Place `train.csv`, `validation.csv`, and `test.csv` (with `text` and `label` columns using `-1, 0, 1`) inside `data/raw/`.
2. Set `source = "csv"` under `[dataset]`.
3. Run `python -m core.pipeline --config config.toml --retrain`.

### 4. Validate `config.toml` Before Running
```powershell
python -m core.config
```
