# Hospitality Tech Platform — Survey Analysis & Dashboard

This repository contains two deliverables built on `hospitality_survey_cleaned.csv`:

1. **`Hospitality_Survey_Analysis.ipynb`** — a step-by-step Google Colab notebook covering descriptive analysis, cross-tabulation with Chi-Square diagnostics, classification (KNN / Decision Tree / Random Forest / Gradient Boosting) with full metrics + ROC + confusion matrices, and K-Means clustering with elbow chart + 3D PCA visualization.
2. **`app.py`** — an interactive Streamlit dashboard version of the same analysis, with filters and live model re-training.

---

## Part 1 — Running the notebook in Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com) and choose **File → Upload notebook**.
2. Upload `Hospitality_Survey_Analysis.ipynb`.
3. Run cells in order from top to bottom (**Runtime → Run all** works too).
4. When you reach the **"Upload and Load the Dataset"** cell, click **Choose Files** and select `hospitality_survey_cleaned.csv` from your computer.
5. All charts, model metrics, and the 3D cluster visualization will render inline. No setup or installs are required — Colab already has every library this notebook uses.

---

## Part 2 — Deploying the Streamlit dashboard

### Step A: Push this code to GitHub

```bash
git init
git add app.py requirements.txt README.md
git commit -m "Initial commit: hospitality survey dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

(Do **not** commit the CSV file if it contains sensitive data — the app is built to upload it at runtime via the sidebar instead.)

### Step B: Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **"New app"**.
3. Select your repository, branch (`main`), and set the **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Cloud will automatically install everything listed in `requirements.txt`.
5. Once deployed, open the live app URL, and use the sidebar **file uploader** to upload `hospitality_survey_cleaned.csv`.

### Step C: Running it locally instead (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown in your terminal (typically `http://localhost:8501`) and upload the CSV via the sidebar.

---

## Dashboard structure

The Streamlit app has 5 tabs:

- **Descriptive Analysis** — summary stats, distributions, property/interest composition, with live filters by property type and location.
- **Cross-Tab & Diagnostic** — pick any two categorical variables for a live cross-tabulation with automatic Chi-Square significance testing, plus correlation and challenge-feature co-occurrence heatmaps.
- **Classification Models** — trains KNN, Decision Tree, Random Forest, and Gradient Boosting live on your filtered data; shows accuracy/precision/recall/F1, confusion matrices, ROC curves, and feature importance for the best model.
- **K-Means Clustering** — elbow chart, silhouette score, an adjustable cluster-count slider, cluster profiling table, and an interactive 3D PCA cluster visualization.
- **Executive Summary** — headline demand, pricing, and segment numbers in one view.

## Notes

- The dashboard re-trains models and re-fits K-Means live based on whatever filters you apply in the sidebar, so insights always reflect the currently selected subset of respondents.
- If you filter down to fewer than ~20–30 rows, the app will warn you that model/cluster results may become unstable — this is expected behavior, not a bug.
- The notebook and dashboard share the same underlying logic, so any insight you see in one should reproduce in the other given the same data and filters.
