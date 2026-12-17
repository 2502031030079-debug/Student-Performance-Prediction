# 🎓 EduPredict — Student Performance Prediction System

**Predict · Explain · Act.** EduPredict is an end-to-end machine-learning application that predicts a student's
**final exam score**, **grade**, **Pass/Fail outcome** and **risk level** early. It explains *why* each prediction
was made and recommends the actions that would help most, so teachers can support students before it is too late.

> AI / Machine Learning project · Suggested topic 2 (ML: Student Performance Prediction System)

![Dashboard](screenshots/01_dashboard.png)

---

## ✨ Features

| Module | What it does |
|---|---|
| **Dashboard** | Class KPIs, risk distribution, scores by class group, students needing attention, recent activity |
| **Predict** | Live prediction with a score gauge, grade, pass chance and risk, plus quick demo profiles |
| **Explainable AI** | A waterfall chart of the marks each factor adds or removes. The contributions add up exactly to the prediction |
| **Action plan** | Habit changes ranked by expected marks gained, plus a sensitivity (tornado) chart |
| **Scenario Studio** | Change a student's habits with sliders and compare current vs scenario. Explore one factor across its range |
| **Student records** | SQLite database with search and filters, history, re-assess, re-score, delete, CSV export and a **PDF report** per student |
| **Batch upload** | Score a whole class from a CSV, with validation and a template. Download the results or save them all |
| **Analytics** | Interactive filters and charts over the 1,000-student dataset |
| **Model monitoring** | Model comparison, ROC, residuals, confusion matrix, a model card and **one-click retraining** with versioning |
| **REST API** | FastAPI endpoints `/predict`, `/predict/batch`, `/explain`, `/model`, `/schema` and `/health`, with OpenAPI docs |

## 📊 Results (unseen test set, 200 students)

| Task | Selected model | Score |
|---|---|---|
| Final score (regression) | Ridge Regression | **R² 0.776**, MAE 3.43 marks, 5-fold CV R² 0.808 ± 0.022 |
| Pass / Fail (classification) | Logistic Regression | **Accuracy 83.5 %**, ROC AUC 0.918, 5-fold CV accuracy 86.6 % |

Four regressors (Linear, Ridge, Random Forest, Gradient Boosting) and three classifiers (Logistic Regression,
Random Forest, Gradient Boosting) are compared. The best model of each type is selected automatically.

## 🚀 Quick start (Windows)

Double-click **`START_APP.bat`**. It installs the libraries, starts the REST API and opens the web app at
<http://localhost:8501>.

To start it manually, open a terminal in the project folder (Python 3.10+):

```powershell
python -m pip install -r requirements.txt
python -m uvicorn api:app --port 8000          # REST API  → http://127.0.0.1:8000/docs
python -m streamlit run app.py                 # Web app   → http://localhost:8501
```

The web app also works without the API; the sidebar then shows "API offline".

Optional commands:

```powershell
python train.py               # retrain, print the metrics and save a new model version
python generate_dataset.py    # re-create student_performance.csv (fixed seed, same data)
python -m pytest              # run the full test suite
```

## 🏗️ Architecture

```
student_performance.csv ──► core/data.py (load · validate)
                                   │
            core/ml.py (train · compare · select · explain · action plan) ──► models/ (versioned registry)
                                   │
        ┌──────────────────────────┼───────────────────────────┐
 Streamlit web app           FastAPI REST API              train.py CLI
 (app.py + views/)             (api.py)                    (retraining)
        │
 core/db.py (SQLite records) · core/report.py (PDF reports)
```

```
├── app.py                 Streamlit entry point (navigation, theme, sidebar status)
├── views/                 One file per page (dashboard, predict, scenarios, students, batch, analytics, model, api_docs, about)
├── core/
│   ├── config.py          Paths, constants, feature definitions, risk & grade bands, logging
│   ├── data.py            Dataset generation, loading and CSV validation
│   ├── ml.py              Pipelines, model comparison, registry, prediction, explanations, action plan
│   ├── db.py              SQLite student records & prediction history
│   ├── report.py          Per-student PDF report (ReportLab)
│   └── ui.py              Design system: CSS, Plotly theme, KPI cards, gauge, input form
├── api.py                 FastAPI REST API
├── train.py               Command-line training
├── tests/                 pytest suite (data, ML, DB, PDF, API, every UI page, end-to-end flows)
├── tools/                 Screenshot capture and report builder
├── student_performance.csv
├── requirements.txt
├── START_APP.bat
└── Project_Report.pdf
```

## 🧠 Machine-learning approach

1. **Data:** 1,000 students with 11 features: study hours, attendance, previous score, assignments, sleep, age,
   gender, parent education, tutoring, internet access and extracurricular activities. The data is synthetic and
   reproducible (fixed seed). Pass mark is 60; the pass rate is 64 %.
2. **Preprocessing:** `StandardScaler` for numeric features and `OneHotEncoder` for categorical features, inside a
   `ColumnTransformer` + `Pipeline`.
3. **Validation:** stratified 80/20 split plus 5-fold cross-validation.
4. **Explainability:** each factor's contribution is `(value − average) × coefficient` from the linear model, plus a
   baseline. This is exact, not an approximation.
5. **Risk bands** are based on pass probability: Low ≥ 75 %, Medium 40–75 %, High < 40 %.
   **Grades:** A ≥ 85, B ≥ 75, C ≥ 65, D ≥ 60, F < 60.

## 🔌 REST API example

```python
import requests
student = {"study_hours_per_week": 15, "attendance_percent": 85, "previous_exam_score": 65,
           "assignments_completed": 6, "sleep_hours": 7, "age": 19, "gender": "Male",
           "parent_education": "High School", "tutoring": "No", "internet_access": "Yes",
           "extracurricular": "No"}
print(requests.post("http://127.0.0.1:8000/predict", json=student).json())
# {'predicted_score': 61.1, 'predicted_grade': 'D', 'predicted_result': 'Pass', 'pass_probability': 0.6212, 'risk_level': 'Medium'}
```

## 🧪 Testing

```powershell
python -m pytest
```

The tests cover:

- dataset reproducibility and validation;
- model-quality thresholds and known predictions;
- explanations adding up exactly;
- database and PDF generation;
- every API endpoint, including rejection of invalid input;
- every UI page rendering without errors;
- end-to-end flows: save, edit, delete, batch save and retrain.

## 🛠️ Tech stack

Python · Pandas · NumPy · scikit-learn · Streamlit · Plotly · FastAPI · Uvicorn · Pydantic · SQLite · ReportLab · pytest

---

*Educational project. Predictions support, and do not replace, a teacher's professional judgement.*
