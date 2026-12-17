"""Dashboard: overview of tracked students, risk and recent activity."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import APP_NAME
from core.db import history, list_students
from core.ui import (RISK_COLORS, api_status, chart, footer, get_bundle, kpi_row, pct, pill, section)

bundle = get_bundle()
meta = bundle["meta"]
students = list_students()
api = api_status()

st.markdown(f"""
<div class="hero">
  <h1>Welcome to {APP_NAME} 👋</h1>
  <p>Predict final exam scores, spot at-risk students early, understand <b>why</b>, and plan
     the actions that will make the biggest difference.</p>
  <div class="chips">
    <span class="chip">🤖 {meta['best_regressor']} · R² {meta['r2']:.2f}</span>
    <span class="chip">✅ {meta['best_classifier']} · {meta['accuracy']:.1%} accuracy</span>
    <span class="chip">📈 ROC AUC {meta['roc_auc']:.2f}</span>
    <span class="chip">🧪 Model v{meta.get('version', 1)}</span>
    <span class="chip">{'🟢 API online' if api else '⚪ API offline'}</span>
  </div>
</div>""", unsafe_allow_html=True)

if students.empty:
    st.info("No students yet. Add one on the **Predict** page or upload a class on **Batch Upload**.")
    st.page_link("views/predict.py", label="Make your first prediction", icon=":material/arrow_forward:")
    st.stop()

n = len(students)
high = int((students["risk_level"] == "High").sum())
medium = int((students["risk_level"] == "Medium").sum())
pass_rate = (students["predicted_result"] == "Pass").mean()
kpi_row([
    ("Students tracked", f"{n}", f"{students['class_group'].nunique()} class groups", "👥", "indigo"),
    ("High risk", f"{high}", f"{high / n:.0%} of students · {medium} medium", "🚨", "red"),
    ("Avg predicted score", f"{students['predicted_score'].mean():.1f}",
     f"class benchmark {bundle['class_average']:.1f}", "🎯", "indigo"),
    ("Predicted pass rate", f"{pass_rate:.0%}", f"{int((students['predicted_result'] == 'Fail').sum())} predicted to fail",
     "✅", "green"),
])
st.write("")

c1, c2, c3 = st.columns([1, 1.25, 1.25])
with c1:
    with st.container(border=True):
        counts = students["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.68, sort=False,
                               marker=dict(colors=[RISK_COLORS[k] for k in counts.index], line=dict(color="white", width=3)),
                               textinfo="none", hovertemplate="%{label}: %{value} students<extra></extra>"))
        fig.update_layout(title="Risk distribution", showlegend=True,
                          annotations=[dict(text=f"<b style='font-size:26px'>{n}</b><br><span style='color:#64748B'>students</span>",
                                            showarrow=False)])
        chart(fig, 300)
with c2:
    with st.container(border=True):
        fig = px.box(students, x="class_group", y="predicted_score", color="class_group", points="all",
                     labels={"class_group": "Class group", "predicted_score": "Predicted score"},
                     title="Predicted scores by class group")
        fig.add_hline(y=60, line_dash="dot", line_color="#EF4444", annotation_text="Pass mark")
        fig.update_layout(showlegend=False)
        chart(fig, 300)
with c3:
    with st.container(border=True):
        fig = px.scatter(students, x="study_hours_per_week", y="predicted_score", color="risk_level",
                         color_discrete_map=RISK_COLORS, hover_name="name",
                         labels={"study_hours_per_week": "Study hours / week", "predicted_score": "Predicted score",
                                 "risk_level": "Risk"}, title="Study effort vs predicted score")
        fig.update_traces(marker=dict(size=10, line=dict(color="white", width=1)))
        chart(fig, 300)

left, right = st.columns([1.5, 1])
with left:
    with st.container(border=True):
        section("Students needing attention", "🚨")
        watch = students.sort_values("pass_probability").head(8)
        st.dataframe(
            watch[["student_code", "name", "class_group", "predicted_score", "pass_probability", "risk_level"]],
            hide_index=True, width="stretch",
            column_config={
                "student_code": "ID", "name": "Student", "class_group": "Class",
                "predicted_score": st.column_config.NumberColumn("Score", format="%.1f"),
                "pass_probability": st.column_config.ProgressColumn("Pass chance", min_value=0, max_value=1, format="percent"),
                "risk_level": "Risk"})
        st.page_link("views/students.py", label="Open all student records", icon=":material/arrow_forward:")
with right:
    with st.container(border=True):
        section("Recent activity", "🕒")
        log = history(limit=7)
        names = dict(zip(students["student_code"], students["name"]))
        if log.empty:
            st.caption("No activity yet.")
        for _, r in log.iterrows():
            st.markdown(
                f'<div class="action"><div class="t">{names.get(r["student_code"], r["student_code"])}'
                f'<div class="muted">{r["created_at"].replace("T", " ")[:16]} · {r["source"]}</div></div>'
                f'<div class="p">{r["predicted_score"]:.1f} pts · {pct(r["pass_probability"])}</div>'
                f'{pill(r["risk_level"])}</div>', unsafe_allow_html=True)

st.write("")
q1, q2, q3, q4 = st.columns(4)
q1.page_link("views/predict.py", label="Predict a student", icon=":material/psychology:")
q2.page_link("views/scenarios.py", label="Plan improvements", icon=":material/tune:")
q3.page_link("views/batch.py", label="Upload a class CSV", icon=":material/upload_file:")
q4.page_link("views/model.py", label="Check model health", icon=":material/monitor_heart:")
footer()
