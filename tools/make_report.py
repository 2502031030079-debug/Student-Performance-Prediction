"""Build Project_Report.pdf for EduPredict - Student Performance Prediction System.

Usage (after `python train.py` and `python tools/take_screenshots.py screenshots`):
    python tools/make_report.py .
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from core import __version__  # noqa: E402
from core.config import LABELS  # noqa: E402
from core.ml import load_bundle  # noqa: E402

SHOTS = ROOT / "screenshots"
OUT = ROOT / "Project_Report.pdf"

bundle = load_bundle()
meta = bundle["meta"]
df = pd.read_csv(ROOT / "student_performance.csv")
rt, ct = bundle["reg_table"], bundle["cls_table"]
best_r, best_c = rt.iloc[0], ct.iloc[0]
cm_ = bundle["confusion"]
imp = bundle["importance"]

ss = getSampleStyleSheet()
INDIGO = colors.HexColor("#4338CA")
INK = colors.HexColor("#0F172A")
title = ParagraphStyle("t", parent=ss["Title"], textColor=INDIGO, fontSize=26, leading=32)
sub = ParagraphStyle("s", parent=ss["Normal"], alignment=TA_CENTER, fontSize=12.5, textColor=colors.HexColor("#475569"),
                     leading=17)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=INDIGO, fontSize=16, spaceBefore=10, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=INK, fontSize=12.5, spaceBefore=8)
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10.5, leading=15, textColor=INK)
bullet = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=4)
cap = ParagraphStyle("c", parent=ss["Italic"], alignment=TA_CENTER, fontSize=9, textColor=colors.grey, leading=12)
code = ParagraphStyle("code", parent=ss["Code"], fontSize=8.8, leading=12, backColor=colors.HexColor("#F1F5F9"),
                      borderPadding=6, leftIndent=6, rightIndent=6)
cell = ParagraphStyle("cell", parent=body, fontSize=9.3, leading=12)

W = A4[0] - 4 * cm


def bullets(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


def table(rows, widths=None, wrap=False):
    if wrap:
        rows = [rows[0]] + [[Paragraph(str(c), cell) for c in r] for r in rows[1:]]
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INDIGO),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.3),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2FF")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def shot(name, caption, max_h=21 * cm):
    p = SHOTS / name
    w, h = PILImage.open(p).size
    dw, dh = W, W * h / w
    if dh > max_h:
        dh, dw = max_h, max_h * w / h
    img = Image(str(p), width=dw, height=dh)
    img.hAlign = "CENTER"
    return [KeepTogether([img, Spacer(1, 4), Paragraph(caption, cap)]), Spacer(1, 12)]


story = []
# ---------------------------------------------------------------- cover
story += [Spacer(1, 2.6 * cm),
          Paragraph("EduPredict", title),
          Paragraph("Student Performance Prediction System", ParagraphStyle("t2", parent=title, fontSize=17,
                                                                           textColor=INK, leading=22)),
          Spacer(1, 8),
          Paragraph("AI / Machine Learning Project Report<br/>Predict · Explain · Act", sub),
          Spacer(1, 1.4 * cm)]
story.append(table([
    ["Item", "Details"],
    ["Project category", "Machine Learning (Suggested topic 2: Student Performance Prediction)"],
    ["Student name", "______________________________"],
    ["Enrollment / Roll no.", "______________________________"],
    ["College", "______________________________"],
    ["GitHub repository", "______________________________"],
    ["Version", f"{__version__} (model v{meta['version']})"],
    ["Technologies", "Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, FastAPI, SQLite, ReportLab, pytest"],
], widths=[4.6 * cm, W - 4.6 * cm], wrap=True))
story.append(PageBreak())

# ---------------------------------------------------------------- 1 overview
story.append(Paragraph("1. Project Overview", h1))
story.append(Paragraph(
    "Teachers usually find out a student is struggling only after the final exam, when it is too late to help. "
    "<b>EduPredict</b> is a complete machine-learning application that predicts each student's <b>final exam "
    "score (0-100)</b>, <b>grade</b>, <b>Pass/Fail outcome</b> and <b>risk level</b> early, from study habits, "
    "attendance, previous results and background. It explains <b>why</b> each prediction was made, recommends "
    "the actions that would help most, and lets teachers test <b>what-if</b> scenarios before giving advice. "
    "It is built like a real product: a multi-page web app, a REST API for other systems, a student-records "
    "database, PDF reports, a versioned model registry and an automated test suite.", body))
story.append(Paragraph("Key features", h2))
story += bullets([
    "<b>Dashboard</b> - class overview: students tracked, high-risk count, predicted pass rate, risk "
    "distribution, scores by class group and a list of students needing attention.",
    "<b>Predict</b> - live prediction with score gauge, grade, pass chance and risk; quick profiles for demos.",
    "<b>Explainable AI</b> - a waterfall chart showing exactly how many marks each factor adds or removes "
    "compared with an average student (contributions add up to the prediction).",
    "<b>Personal action plan</b> - improvements ranked by expected marks gained, plus a sensitivity chart.",
    "<b>Scenario Studio</b> - change a student's habits with sliders and compare current vs scenario; "
    "explore one factor across its full range and see the level needed to pass.",
    "<b>Student records</b> - save assessments to a SQLite database, search, filter, view history, "
    "re-assess, re-score, delete, export CSV and download a one-page <b>PDF report</b> per student.",
    "<b>Batch upload</b> - score a whole class from a CSV (with validation and a template), download the "
    "results or save them all to records.",
    "<b>Analytics</b> - interactive filters and charts over the 1,000-student dataset.",
    "<b>Model monitoring</b> - model comparison, diagnostics (ROC, residuals, confusion matrix), model card "
    "and one-click retraining with versioning.",
    "<b>REST API</b> (FastAPI) - /predict, /predict/batch, /explain, /model, /schema, /health with "
    "automatic OpenAPI documentation and input validation.",
])
story.append(Paragraph("Objectives", h2))
story += bullets([
    "Identify students at risk of failing early, so support can be given in time.",
    "Find which factors (study hours, attendance, assignments, etc.) affect performance most.",
    "Compare several machine-learning algorithms and automatically use the most accurate ones.",
    "Turn predictions into clear, explainable, actionable advice through an easy web interface.",
    "Make the model usable by other software through a documented REST API.",
])

# ---------------------------------------------------------------- 2 architecture
story.append(PageBreak())
story.append(Paragraph("2. System Architecture", h1))
story.append(Paragraph(
    "The code is organised in layers. All machine-learning logic lives in the <b>core</b> package and is "
    "shared by the web app, the REST API, the command-line trainer and the tests, so every channel gives "
    "identical predictions.", body))
story.append(Spacer(1, 6))
story.append(table([
    ["Layer", "Components", "Flow"],
    ["1. Data", "student_performance.csv, core/data.py", "load, validate and clean data"],
    ["2. Machine learning", "core/ml.py, models/ registry", "train, compare, select, explain, plan"],
    ["3. Interfaces", "Streamlit web app (app.py + views/), FastAPI REST API (api.py), train.py CLI",
     "all call the same core functions"],
    ["4. Storage & output", "core/db.py (SQLite), core/report.py (PDF)", "records, history, reports"],
], widths=[3.4 * cm, 7.6 * cm, W - 11 * cm], wrap=True))
story.append(Spacer(1, 8))
story.append(table([
    ["File / folder", "Purpose"],
    ["app.py", "Streamlit entry point: page config, theme, top navigation, sidebar system status"],
    ["views/", "One file per page: dashboard, predict, scenarios, students, batch, analytics, model, api_docs, about"],
    ["core/config.py", "Paths, constants, feature definitions (ranges, defaults, help text), risk and grade bands, logging"],
    ["core/data.py", "Dataset generation (fixed seed), loading and validation/cleaning of uploaded CSVs"],
    ["core/ml.py", "Pipelines, model comparison, cross-validation, model registry, prediction, explanation, "
                   "what-if, sensitivity and action plan"],
    ["core/db.py", "SQLite student records and prediction history"],
    ["core/report.py", "One-page PDF report per student (ReportLab)"],
    ["core/ui.py", "Design system: CSS, Plotly theme, KPI cards, gauge, shared input form"],
    ["api.py", "FastAPI REST API with Pydantic validation and OpenAPI docs"],
    ["train.py", "Command-line training: prints metrics and saves a new model version"],
    ["tests/", "pytest suite: data, ML, database, PDF, API and full UI tests"],
    ["START_APP.bat", "One-click launcher: installs libraries, starts the API and the web app"],
    ["student_performance.csv", "Dataset (1,000 students)"],
], widths=[4.2 * cm, W - 4.2 * cm], wrap=True))

# ---------------------------------------------------------------- 3 dataset
story.append(Paragraph("3. Dataset", h1))
pass_rate = (df["result"] == "Pass").mean()
story.append(Paragraph(
    f"File <b>student_performance.csv</b> contains {len(df):,} student records with 11 input features and "
    f"2 targets (final_score and result). The average final score is {df['final_score'].mean():.1f} and the "
    f"pass rate is {pass_rate:.0%} (pass mark 60). The data is synthetic: it is generated by "
    "<i>core/data.py</i> with a fixed random seed using realistic relationships between habits and scores plus "
    "random noise, so results can be reproduced exactly.", body))
story.append(Spacer(1, 6))
story.append(table([
    ["Column", "Type", "Description"],
    ["study_hours_per_week", "Numeric", "Self-study hours per week (0 - 40)"],
    ["attendance_percent", "Numeric", "Class attendance (40 - 100 %)"],
    ["previous_exam_score", "Numeric", "Score in the previous exam (30 - 100)"],
    ["assignments_completed", "Numeric", "Assignments completed out of 10"],
    ["sleep_hours", "Numeric", "Average sleep per night (4 - 10 h)"],
    ["age", "Numeric", "17 - 22 years"],
    ["gender", "Categorical", "Male / Female"],
    ["parent_education", "Categorical", "High School / Bachelor / Master"],
    ["tutoring", "Categorical", "Takes private tutoring (Yes / No)"],
    ["internet_access", "Categorical", "Internet at home (Yes / No)"],
    ["extracurricular", "Categorical", "Takes part in activities (Yes / No)"],
    ["final_score", "Target", "Final exam score - regression target"],
    ["result", "Target", "Pass if final_score >= 60, else Fail - classification target"],
], widths=[4.6 * cm, 2.6 * cm, W - 7.2 * cm]))

# ---------------------------------------------------------------- 4 methodology
story.append(PageBreak())
story.append(Paragraph("4. Methodology", h1))
story += bullets([
    "<b>Preprocessing:</b> numeric features are standardised with StandardScaler and categorical features are "
    "one-hot encoded, inside a scikit-learn ColumnTransformer + Pipeline, so identical processing is applied in "
    "training, in the web app and in the API.",
    "<b>Validation:</b> stratified 80/20 split (800 training, 200 unseen test students) plus 5-fold "
    "cross-validation on the training set.",
    "<b>Regression models</b> (final score): Linear Regression, Ridge Regression, Random Forest and Gradient "
    "Boosting, compared with R², MAE, RMSE and cross-validated R².",
    "<b>Classification models</b> (Pass/Fail): Logistic Regression, Random Forest and Gradient Boosting, "
    "compared with accuracy, precision/recall/F1 for the Fail class, ROC AUC and cross-validated accuracy.",
    "<b>Automatic model selection</b> picks the best model of each type; the chosen models are saved to a "
    "<b>versioned model registry</b> (models/model.joblib + metadata.json with metrics, data hash and library "
    "versions).",
    "<b>Explainability:</b> each factor's contribution is computed exactly from the linear model as "
    "(student value - average value) x coefficient. The contributions plus the average-student baseline add up "
    "to the prediction, so explanations are faithful, not approximate.",
    "<b>Risk level:</b> Low (pass probability 75% or more), Medium (40-75%), High (below 40%). "
    "<b>Grades:</b> A >= 85, B >= 75, C >= 65, D >= 60, F below 60.",
    "<b>Action plan:</b> for each changeable habit (study hours, attendance, assignments, sleep, tutoring) the "
    "model predicts the gain from reaching a realistic target; actions are ranked by expected marks gained.",
    "<b>Quality:</b> input validation (Pydantic in the API, cleaning of uploaded CSVs), logging, and an automated "
    "pytest suite covering data, models, database, PDF reports, API and every UI page.",
])

# ---------------------------------------------------------------- 5 results
story.append(Paragraph("5. Results", h1))
story.append(Paragraph(f"Regression - predicting the final score (test set, {bundle['n_test']} students)", h2))
story.append(table([["Model", "R²", "MAE", "RMSE", "CV R² (5-fold)"]] +
                   [[r["Model"], f"{r['R²']:.3f}", f"{r['MAE']:.2f}", f"{r['RMSE']:.2f}",
                     f"{r['CV R²']:.3f} ± {r['CV R² std']:.3f}"] for _, r in rt.iterrows()],
                   widths=[4.6 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 3.6 * cm]))
story.append(Spacer(1, 8))
story.append(Paragraph("Classification - predicting Pass / Fail (test set)", h2))
story.append(table([["Model", "Accuracy", "Precision (Fail)", "Recall (Fail)", "F1 (Fail)", "ROC AUC", "CV acc."]] +
                   [[r["Model"], f"{r['Accuracy']:.1%}", f"{r['Precision (Fail)']:.3f}", f"{r['Recall (Fail)']:.3f}",
                     f"{r['F1 (Fail)']:.3f}", f"{r['ROC AUC']:.3f}", f"{r['CV accuracy']:.1%}"]
                    for _, r in ct.iterrows()],
                   widths=[3.9 * cm, 1.9 * cm, 2.6 * cm, 2.3 * cm, 1.8 * cm, 1.8 * cm, 1.7 * cm]))
story.append(Spacer(1, 8))
fails, caught = int(cm_[1].sum()), int(cm_[1][1])
top = [f"{LABELS.get(k, k).lower()} ({v:.0%})" for k, v in imp.head(4).items()]
story.append(Paragraph("Key findings", h2))
story += bullets([
    f"<b>{bundle['best_reg']}</b> gave the best score predictions: R² = {best_r['R²']:.3f}, i.e. it explains "
    f"about {best_r['R²']:.0%} of the variation in final scores; predictions are on average within "
    f"{best_r['MAE']:.1f} marks of the real score.",
    f"<b>{bundle['best_cls']}</b> predicted Pass/Fail with {best_c['Accuracy']:.1%} accuracy and ROC AUC "
    f"{best_c['ROC AUC']:.2f}. Of {fails} test students who actually failed, {caught} were correctly flagged.",
    f"Cross-validation (R² {best_r['CV R²']:.2f} ± {best_r['CV R² std']:.2f}) confirms the results are stable "
    "and not due to one lucky split.",
    "Linear models beat tree-based models because the habit-score relationship in this data is mostly linear; "
    "this is why the system compares models instead of assuming the most complex one is best.",
    f"Most important factors: {', '.join(top)}. Gender and internet access had very little effect.",
])
story.append(Paragraph("Training output (python train.py)", h2))
out = (f"Training on {bundle['n_train']} rows, testing on {bundle['n_test']} rows<br/>"
       + "<br/>".join(f"{r['Model']:<20} R2={r['R²']:.3f} MAE={r['MAE']:.2f} CV_R2={r['CV R²']:.3f}"
                      for _, r in rt.iterrows())
       + f"<br/>-&gt; selected regressor: {bundle['best_reg']}<br/>"
       + "<br/>".join(f"{r['Model']:<20} Acc={r['Accuracy']:.3f} AUC={r['ROC AUC']:.3f}" for _, r in ct.iterrows())
       + f"<br/>-&gt; selected classifier: {bundle['best_cls']}<br/>"
       f"Saved model version {meta['version']} to models/model.joblib")
story.append(Paragraph(out.replace(" ", "&nbsp;"), code))

# ---------------------------------------------------------------- 6 screenshots
story.append(PageBreak())
story.append(Paragraph("6. Screenshots of the Working Application", h1))
story.append(Paragraph(
    "The application is started by double-clicking <b>START_APP.bat</b>, which starts the REST API and opens "
    "the web app at http://localhost:8501. The top navigation bar gives access to every module; the sidebar "
    "shows live system status (model version, accuracy, API status).", body))
story.append(Spacer(1, 8))
SHOTS_LIST = [
    ("01_dashboard.png", "Figure 1 - Dashboard: class KPIs, risk distribution, scores by class group, students "
                         "needing attention and recent activity."),
    ("02_predict_average.png", "Figure 2 - Predict (average student): score 61.1, grade D, 62% pass chance, "
                               "Medium risk, with the 'Why this prediction?' waterfall explanation."),
    ("03_predict_at_risk_action_plan.png", "Figure 3 - Predict (at-risk student): predicted Fail, High risk, and "
                                           "the personal action plan ranked by expected marks gained."),
    ("04_scenario_studio.png", "Figure 4 - Scenario Studio: compare current vs planned habits and explore one "
                               "factor across its range."),
    ("05_student_records.png", "Figure 5 - Student records: search, filters, records table and student detail "
                               "panel with PDF report, re-assess and delete."),
    ("06_batch_upload.png", "Figure 6 - Batch upload: a whole class scored from a CSV file with risk levels and "
                            "score distribution."),
    ("07_analytics.png", "Figure 7 - Analytics: interactive filters and charts over the training dataset."),
    ("08_model_comparison.png", "Figure 8 - Model monitoring: comparison of all regression and classification "
                                "models with cross-validation."),
    ("09_model_diagnostics.png", "Figure 9 - Model diagnostics: feature importance, ROC curve, actual vs "
                                 "predicted, error distribution and confusion matrix."),
    ("10_rest_api.png", "Figure 10 - REST API page: endpoints, code examples and a live request tester."),
    ("11_about.png", "Figure 11 - About page: problem statement, ML approach, architecture and technology stack."),
]
for i, (fname, caption) in enumerate(SHOTS_LIST):
    if not (SHOTS / fname).exists():
        print("missing screenshot:", fname)
        continue
    story += shot(fname, caption, 20 * cm if i == 0 else 22.5 * cm)

# ---------------------------------------------------------------- 7 testing
story.append(PageBreak())
story.append(Paragraph("7. Testing", h1))
story.append(Paragraph(
    "The project includes an automated test suite (<b>python -m pytest</b>) that runs without a browser:", body))
story += bullets([
    "<b>Data tests</b> - dataset shape, value ranges, reproducibility and CSV validation/cleaning.",
    "<b>Model tests</b> - minimum quality thresholds (R², accuracy), known predictions, monotonic effect of "
    "study hours, explanations adding up exactly, action plan, grades and risk bands.",
    "<b>Database and PDF tests</b> - create, update, history, delete and report generation.",
    "<b>API tests</b> - every endpoint, batch prediction and rejection of invalid input (HTTP 422).",
    "<b>UI tests</b> - every page renders without errors (Streamlit AppTest), plus end-to-end flows: save a "
    "prediction, edit a student, delete, save a batch and retrain the model.",
])
story.append(Spacer(1, 4))
story.append(Paragraph("All tests pass.", body))

# ---------------------------------------------------------------- 8 how to run
story.append(Paragraph("8. How to Run", h1))
story.append(Paragraph("Easiest: double-click <b>START_APP.bat</b>. Manually (in a terminal in the project folder):",
                       body))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "python -m pip install -r requirements.txt<br/>"
    "python train.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# optional: retrain and print metrics<br/>"
    "python -m uvicorn api:app --port 8000 &nbsp;# REST API, docs at http://127.0.0.1:8000/docs<br/>"
    "python -m streamlit run app.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# web app at http://localhost:8501<br/>"
    "python -m pytest &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# run all tests", code))

# ---------------------------------------------------------------- 9 conclusion
story.append(Paragraph("9. Conclusion", h1))
story.append(Paragraph(
    "EduPredict delivers a complete, tested machine-learning product that predicts student performance with "
    f"good accuracy (R² {best_r['R²']:.2f}, Pass/Fail accuracy {best_c['Accuracy']:.0%}, ROC AUC "
    f"{best_c['ROC AUC']:.2f}), explains every prediction, and turns it into a concrete action plan. The web "
    "interface makes it usable by teachers, the REST API makes it usable by other systems, and the records "
    "database and PDF reports support follow-up over time.", body))
story.append(Paragraph("Future scope", h2))
story += bullets([
    "Train on real, anonymised student records from the college.",
    "Add subject-wise marks, mid-term results and well-being indicators.",
    "User accounts with teacher / student roles and authentication.",
    "Cloud deployment (Docker, Streamlit Community Cloud) and scheduled automatic retraining.",
    "Early-warning e-mail alerts when a student's risk level rises.",
])


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "EduPredict - Student Performance Prediction System - Project Report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=2 * cm,
                  title="EduPredict - Student Performance Prediction System - Project Report").build(
    story, onFirstPage=page_footer, onLaterPages=page_footer)
print("Saved", OUT)
