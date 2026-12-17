"""About: project overview, architecture and technology stack."""
import streamlit as st

from core import APP_NAME, __version__
from core.ui import footer, get_bundle, get_data, page_header, section

bundle, df = get_bundle(), get_data()
meta = bundle["meta"]
page_header("ℹ️", f"About {APP_NAME}", "Student Performance Prediction System · AI / Machine Learning project")

a, b = st.columns([1.2, 1], gap="large")
with a:
    with st.container(border=True):
        section("The problem", "🎯")
        st.markdown("""
Teachers often find out a student is struggling only after the final exam, when it is too late to help.
**EduPredict** predicts each student's final exam score and pass/fail outcome *early*, from study habits,
attendance, previous results and background, so support can be given in time.

**What it does**
- Predicts the **final score (0–100)**, **grade**, **pass probability** and **risk level**
- Explains **why**, showing the marks each factor adds or removes
- Builds an **action plan** ranked by the improvement the model expects
- Lets teachers test **what-if scenarios** before recommending changes
- Manages **student records** with history and downloadable **PDF reports**
- Scores **whole classes** from a CSV file
- Exposes everything through a documented **REST API**
""")
    with st.container(border=True):
        section("Machine-learning approach", "🧠")
        st.markdown(f"""
1. **Data:** {len(df):,} students × 11 features (synthetic, reproducible, generated with a fixed seed).
2. **Preprocessing:** `StandardScaler` for numeric and `OneHotEncoder` for categorical features inside a
   scikit-learn `Pipeline`, so training and prediction always use identical transformations.
3. **Models compared:** Linear, Ridge, Random Forest and Gradient Boosting regressors; Logistic Regression,
   Random Forest and Gradient Boosting classifiers.
4. **Validation:** stratified 80/20 hold-out split plus 5-fold cross-validation.
5. **Selected:** {meta['best_regressor']} (R² {meta['r2']:.3f}, CV R² {meta['cv_r2']:.3f}) and
   {meta['best_classifier']} (accuracy {meta['accuracy']:.1%}, ROC AUC {meta['roc_auc']:.3f}).
6. **Explainability:** exact additive contributions from the linear model; risk bands from the classifier's
   probability (Low ≥ 75%, Medium 40–75%, High < 40%).
""")
with b:
    with st.container(border=True):
        section("Architecture", "🏗️")
        st.graphviz_chart("""
digraph G {
  rankdir=TB; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#C7D2FE", fillcolor="#EEF2FF"];
  edge [color="#94A3B8"];
  data [label="student_performance.csv\\n(dataset)", fillcolor="#F1F5F9", color="#CBD5E1"];
  ml [label="core/ml.py\\ntraining · selection · explainability"];
  reg [label="models/\\nversioned model registry", fillcolor="#F1F5F9", color="#CBD5E1"];
  db [label="data/edupredict.db\\nSQLite student records", fillcolor="#F1F5F9", color="#CBD5E1"];
  ui [label="Streamlit web app\\n(app.py + views/)", fillcolor="#E0E7FF"];
  api [label="FastAPI REST API\\n(api.py)", fillcolor="#E0E7FF"];
  pdf [label="core/report.py\\nPDF reports"];
  user [label="Teachers", shape=ellipse, fillcolor="#ECFDF5", color="#A7F3D0"];
  ext [label="Other systems", shape=ellipse, fillcolor="#ECFDF5", color="#A7F3D0"];
  data -> ml -> reg; reg -> ui; reg -> api; ui -> db; ui -> pdf; user -> ui; ext -> api;
}""", width="stretch")
    with st.container(border=True):
        section("Technology stack", "🧰")
        st.markdown("""
| Layer | Technology |
|---|---|
| Language | Python 3 |
| Data | Pandas, NumPy |
| Machine learning | scikit-learn |
| Web app | Streamlit (multi-page) |
| Charts | Plotly |
| REST API | FastAPI + Uvicorn + Pydantic |
| Storage | SQLite |
| Reports | ReportLab (PDF) |
| Testing | pytest |
""")
    st.caption(f"Version {__version__} · model v{meta.get('version', 1)}. Predictions support, and do not "
               "replace, a teacher's professional judgement.")
footer()
