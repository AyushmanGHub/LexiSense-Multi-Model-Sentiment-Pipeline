# How2Run

Step-by-step guide to run **LexiSense** locally.

---

## 1. Prerequisites
- Python **3.11+**

## 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

## 3. Launch Streamlit App (Uses Pre-Trained Model)
```powershell
streamlit run SentimentApp.py
```
If `streamlit` is not on your default PATH on Windows (e.g. Anaconda):
```powershell
C:\Users\ayush\anaconda3\python.exe -m streamlit run SentimentApp.py
```
Open `http://localhost:8501` in your browser.

## 4. Pipeline & Retraining (Optional)
By default, `config.toml` sets `retrain = false`, so running the pipeline reuses `models/sentiment_pipeline.pkl`:
```powershell
python -m core.pipeline --config config.toml
```
To force retraining all 6 models and regenerating `plots/` and `reports/`:
```powershell
python -m core.pipeline --config config.toml --retrain
```

## 5. Run Tests
```powershell
pytest -v
```
