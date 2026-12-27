# EduGuard AI — Student Dropout Early-Warning Platform

An end-to-end, education-themed **Machine Learning + Flask + Animated Multi-Page Web App** built around the exact schema of your student dropout dataset (`df_clean`).

## Features

- **5 Animated Education Pages**
  1. **Overview (`#home`)** — Animated hero, live KPI counters, 3-step workflow, and top dropout factor preview.
  2. **Predict Student Risk (`#predict`)** — Interactive sliders & preset student personas, live radial risk gauge, adjustable decision threshold, per-student factor impact chart, and tailored counselor action plan.
  3. **Batch Screening (`#batch`)** — Upload a CSV of students (or download a sample) to screen hundreds of students at once, filter the watchlist, and export flagged results.
  4. **Model Insights (`#insights`)** — Compare 8 classification algorithms with animated ROC curves, interactive confusion matrix, feature coefficient chart, and plain-English Logistic Regression vs. Gradient Boosting guidance.
  5. **Upload Data & Retrain (`#retrain`)** — Drop in your exact exported `df_clean` CSV right in the browser to retrain both **Full** and **Early-Warning (no `final_gpa`)** models live.
- **Full vs. Early-Warning Mode** — Toggle anywhere in the app to compare predictions *with* `final_gpa` vs. *without* `final_gpa` (demonstrating data leakage).
- **Zero Node.js / Zero Build Step** — Powered entirely by Python + Flask + scikit-learn (already installed in Anaconda).

## Quick Start (Windows / Anaconda)

1. Open terminal in this folder:
   ```powershell
   cd C:\Users\shubham\.gemini\antigravity\scratch\eduguard-ai
   ```
2. Train models (generates demo dataset & saved `.joblib` artifacts if `data/students.csv` is not present):
   ```powershell
   C:\Users\shubham\anaconda3\python.exe train_models.py
   ```
3. Start the web app:
   ```powershell
   C:\Users\shubham\anaconda3\python.exe app.py
   ```
4. Open **http://127.0.0.1:5000** in your browser.

## Plug In Your Exact `df_clean` Dataset

Export your cleaned DataFrame from Jupyter:

```python
df_clean.to_csv("students.csv", index=False)
```

Then either:
- Upload `students.csv` on the **Retrain** page in the web app, **or**
- Save it as `data/students.csv` and run `train_models.py`.

## Project Structure

```
eduguard-ai/
├── app.py                # Flask REST API + web server
├── train_models.py       # ML training, CV benchmarking, artifact export
├── requirements.txt      # Python dependencies
├── data/                 # Demo or uploaded CSV dataset
├── artifacts/            # Saved .joblib models, metrics.json, feature_stats.json
├── templates/
│   └── index.html        # Multi-page animated UI shell
└── static/
    ├── css/styles.css    # Education-themed design system & animations
    └── js/app.js         # Client-side router, SVG charts, live predictor & uploader
```












