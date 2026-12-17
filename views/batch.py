"""Batch Upload: validate a class CSV, predict every student and save the results."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import FEATURES
from core.data import validate_students
from core.db import next_code, upsert_student
from core.ml import predict
from core.ui import (RISK_COLORS, callout, chart, footer, get_bundle, get_data, kpi_row, page_header, section)

bundle = get_bundle()
page_header("📂", "Batch upload", "Upload a whole class as a CSV file and assess every student in seconds.")

template = get_data()[FEATURES].sample(20, random_state=3).reset_index(drop=True)
template.insert(0, "name", [f"Sample Student {i + 1}" for i in range(len(template))])

with st.container(border=True):
    a, b = st.columns([2, 1], gap="large")
    with a:
        upload = st.file_uploader("Class CSV", type=["csv"], help="One row per student. Required columns: "
                                  + ", ".join(FEATURES) + ". Optional: name, student_code.")
    with b:
        section("Need a file?", "📄")
        st.caption("Download the template, fill it in (Excel works), and upload it.")
        st.download_button("Download template CSV", template.to_csv(index=False).encode(), "class_template.csv",
                           "text/csv", icon=":material/download:", width="stretch")
        use_demo = st.toggle("Use the 20-student sample instead", value=upload is None)

raw = None
if upload is not None:
    try:
        raw = pd.read_csv(upload)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
elif use_demo:
    raw = template

if raw is None:
    st.info("Upload a CSV or switch on the sample to see results.")
    st.stop()

clean, problems = validate_students(raw)
if problems:
    with st.expander(f"⚠️ {len(problems)} data issue(s) found", expanded=clean.empty):
        for p in problems:
            st.markdown(f"- {p}")
if clean.empty:
    st.error("No valid rows to predict.")
    st.stop()

preds = predict(bundle, clean)
out = pd.concat([clean, preds], axis=1)
if "name" not in out.columns:
    out.insert(0, "name", [f"Student {i + 1}" for i in range(len(out))])

n = len(out)
kpi_row([
    ("Students", f"{n}", f"{len(raw) - n} skipped" if len(raw) > n else "all rows valid", "👥", "indigo"),
    ("Avg predicted score", f"{out['predicted_score'].mean():.1f}", f"median {out['predicted_score'].median():.1f}",
     "🎯", "indigo"),
    ("Predicted pass rate", f"{(out['predicted_result'] == 'Pass').mean():.0%}",
     f"{int((out['predicted_result'] == 'Fail').sum())} predicted to fail", "✅", "green"),
    ("High risk", f"{int((out['risk_level'] == 'High').sum())}", "need support now", "🚨", "red"),
])
st.write("")

c1, c2 = st.columns([1, 1.6])
with c1:
    with st.container(border=True):
        counts = out["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.65, sort=False, textinfo="percent",
                               marker=dict(colors=[RISK_COLORS[k] for k in counts.index], line=dict(color="white", width=3))))
        fig.update_layout(title="Risk levels")
        chart(fig, 320)
with c2:
    with st.container(border=True):
        fig = px.histogram(out, x="predicted_score", color="risk_level", nbins=20, color_discrete_map=RISK_COLORS,
                           category_orders={"risk_level": ["Low", "Medium", "High"]},
                           labels={"predicted_score": "Predicted score", "risk_level": "Risk"},
                           title="Predicted score distribution")
        fig.add_vline(x=60, line_dash="dot", line_color="#0F172A", annotation_text="Pass mark")
        fig.update_layout(bargap=.08)
        chart(fig, 320)

with st.container(border=True):
    section("Results", "📋")
    show = out.sort_values("pass_probability")
    lead = [c for c in ("name", "predicted_score", "predicted_grade", "predicted_result", "pass_probability",
                        "risk_level") if c in show.columns]
    show = show[lead + [c for c in show.columns if c not in lead]]
    st.dataframe(show, hide_index=True, width="stretch", height=380, column_config={
        "pass_probability": st.column_config.ProgressColumn("Pass chance", min_value=0, max_value=1, format="percent"),
        "predicted_score": st.column_config.NumberColumn("Score", format="%.1f"),
        "name": "Student", "predicted_grade": "Grade", "predicted_result": "Result", "risk_level": "Risk"})
    s1, s2, s3 = st.columns([1, 1, 1.2])
    s1.download_button("Download results CSV", out.to_csv(index=False).encode(), "class_predictions.csv", "text/csv",
                       icon=":material/download:", type="primary", width="stretch")
    group = s2.text_input("Class / group for saving", value="Batch", label_visibility="collapsed",
                          placeholder="Class / group")
    if s3.button(f"Save all {n} students to records", icon=":material/save:", width="stretch"):
        start = int(next_code().split("-")[1])
        for i, r in out.reset_index(drop=True).iterrows():
            code = str(r["student_code"]) if "student_code" in out.columns and pd.notna(r.get("student_code")) else f"STU-{start + i}"
            upsert_student(code, str(r["name"]), r[FEATURES].to_dict(), r[preds.columns].to_dict(), class_group=group,
                           source="batch", model_version=bundle["meta"].get("version"))
        st.toast(f"Saved {n} students", icon="✅")
        callout(f"✅ Saved {n} students to the records database.", "ok")
        st.page_link("views/students.py", label="Open student records", icon=":material/arrow_forward:")
footer()
