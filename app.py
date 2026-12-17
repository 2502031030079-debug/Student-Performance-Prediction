"""
EduPredict - Student Performance Prediction System
==================================================
Main entry point of the Streamlit web application.

Run:   python -m streamlit run app.py      (or double-click START_APP.bat)
"""
import streamlit as st

from core import APP_NAME, __version__
from core.ui import api_status, get_bundle, inject_css

st.set_page_config(page_title=f"{APP_NAME} · Student Performance Prediction", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")
inject_css()
bundle = get_bundle()
meta = bundle["meta"]

pages = [
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
    st.Page("views/predict.py", title="Predict", icon=":material/psychology:"),
    st.Page("views/scenarios.py", title="Scenario Studio", icon=":material/tune:"),
    st.Page("views/students.py", title="Students", icon=":material/groups:"),
    st.Page("views/batch.py", title="Batch Upload", icon=":material/upload_file:"),
    st.Page("views/analytics.py", title="Analytics", icon=":material/insights:"),
    st.Page("views/model.py", title="Model", icon=":material/model_training:"),
    st.Page("views/api_docs.py", title="API", icon=":material/api:"),
    st.Page("views/about.py", title="About", icon=":material/info:"),
]
nav = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown(f"### 🎓 {APP_NAME}")
    st.caption("Student Performance Prediction System")
    st.divider()
    st.markdown("**System status**")
    api = api_status()
    st.markdown(f'<div class="status"><span class="dot" style="background:#10B981"></span>'
                f'Model v{meta.get("version", 1)} · {meta["best_regressor"]}</div>'
                f'<div class="status"><span class="dot" style="background:#10B981"></span>'
                f'Accuracy {meta["accuracy"]:.1%} · R² {meta["r2"]:.2f}</div>'
                f'<div class="status"><span class="dot" style="background:{"#10B981" if api else "#CBD5E1"}"></span>'
                f'REST API {"online" if api else "offline"}</div>', unsafe_allow_html=True)
    st.caption(f"Trained {meta['trained_at'][:16].replace('T', ' ')} UTC")
    st.divider()
    st.page_link("views/predict.py", label="New prediction", icon=":material/add_circle:")
    st.page_link("views/batch.py", label="Upload a class", icon=":material/upload:")
    st.page_link("views/students.py", label="At-risk students", icon=":material/warning:")
    st.divider()
    st.caption(f"v{__version__} · for educational use")

nav.run()
