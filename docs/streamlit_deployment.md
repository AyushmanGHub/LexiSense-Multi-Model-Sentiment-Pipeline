# Streamlit Deployment Guide

Complete guide to publish this repository on GitHub and deploy **LexiSense** (`SentimentApp.py`) to **Streamlit Community Cloud**.

---

## Pre-Deployment Checklist (Already Configured)
- `SentimentApp.py` is at the repository root and loads `models/sentiment_pipeline.pkl` directly using `@st.cache_resource` (zero training at startup).
- `requirements.txt` contains lean runtime dependencies without unused API/Docker packages.
- `.gitignore` keeps `models/sentiment_pipeline.pkl` (`1.67 MB`), `models/model_metadata.json`, `plots/*.png`, and `reports/*` tracked so the deployed app works out of the box.

---

## Step 1: Initialize Git & Push to GitHub

1. Create a new empty repository on GitHub named **`LexiSense-Multi-Model-Sentiment-Pipeline`**, without initializing a README or `.gitignore`.
2. In your PowerShell terminal inside `c:\Users\ayush\Downloads\LexiSense-Multi-Model-Sentiment-Pipeline`:

```powershell
cd c:\Users\ayush\Downloads\LexiSense-Multi-Model-Sentiment-Pipeline
git init
git add .
git status
git commit -m "Initial commit: LexiSense multi-model sentiment pipeline"
git branch -M main
git remote add origin https://github.com/AyushmanGHub/LexiSense-Multi-Model-Sentiment-Pipeline.git
git push -u origin main
```

> **Note**: Verify `models/sentiment_pipeline.pkl` and `plots/` appear in `git status` before pushing.

---

## Step 2: Deploy on Streamlit Community Cloud

1. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with your GitHub account.
2. Click **"New app"** (or **"Create app"**).
3. Fill in the deployment form:
   - **Repository**: `AyushmanGHub/LexiSense-Multi-Model-Sentiment-Pipeline`
   - **Branch**: `main`
   - **Main file path**: `SentimentApp.py`
4. *(Optional)* Click **Advanced settings** and ensure Python version is **3.11** or **3.12**.
5. Click **"Deploy!"**.

---

## Step 3: Verify the Live App

Once the build finishes (usually 1–2 minutes):
1. Test **Single Prediction** using the quick-try buttons (`Positive`, `Neutral`, `Negative`).
2. Test **Batch CSV Analysis** by uploading a small CSV with a text column.
3. Open **Project Description** in the sidebar to confirm all `plots/` figures and `reports/` tables render cleanly.

---

## Updating the Deployed App Later

Any push to `main` automatically triggers a redeploy on Streamlit Community Cloud:

```powershell
git add .
git commit -m "Update model or dashboard"
git push
```
