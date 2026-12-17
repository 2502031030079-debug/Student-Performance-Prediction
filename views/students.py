"""Students: records database with search, filters, details, history and reports."""
import plotly.graph_objects as go
import streamlit as st

from core.config import FEATURES, LABELS
from core.db import delete_student, history, list_students, upsert_student
from core.ml import action_plan, explain, predict_one
from core.report import student_report
from core.ui import (INDIGO, chart, footer, get_bundle, kpi_row, page_header, pct, pill, section)

bundle = get_bundle()
page_header("👥", "Student records", "Search, filter and follow up every student you have assessed.")

df = list_students()
if df.empty:
    st.info("No students saved yet.")
    st.page_link("views/predict.py", label="Add a student", icon=":material/add:")
    st.stop()

with st.container(border=True):
    a, b, c, d = st.columns([2, 1.2, 1.2, 1])
    q = a.text_input("Search", placeholder="Name or ID", label_visibility="collapsed", icon=":material/search:")
    groups = b.multiselect("Class", sorted(df["class_group"].unique()), placeholder="All classes",
                           label_visibility="collapsed")
    risks = c.multiselect("Risk", ["High", "Medium", "Low"], placeholder="All risk levels",
                          label_visibility="collapsed")
    if d.button("New student", icon=":material/person_add:", width="stretch", type="primary"):
        for k in [k for k in st.session_state if k.startswith("p_")]:
            del st.session_state[k]
        st.switch_page("views/predict.py")

view = df.copy()
if q:
    view = view[view["name"].str.contains(q, case=False) | view["student_code"].str.contains(q, case=False)]
if groups:
    view = view[view["class_group"].isin(groups)]
if risks:
    view = view[view["risk_level"].isin(risks)]

kpi_row([
    ("Showing", f"{len(view)}", f"of {len(df)} students", "👥", "indigo"),
    ("High risk", f"{int((view['risk_level'] == 'High').sum())}", "need support now", "🚨", "red"),
    ("Medium risk", f"{int((view['risk_level'] == 'Medium').sum())}", "monitor closely", "⚠️", "amber"),
    ("Avg score", f"{view['predicted_score'].mean():.1f}" if len(view) else "-", "predicted", "🎯", "indigo"),
])
st.write("")

table_col, detail_col = st.columns([1.55, 1], gap="large")
with table_col:
    with st.container(border=True):
        section("Records", "📋")
        st.caption("Click a row to open the student's profile.")
        sel = st.dataframe(
            view[["student_code", "name", "class_group", "predicted_score", "predicted_grade", "pass_probability",
                  "risk_level"]],
            hide_index=True, width="stretch", height=470, on_select="rerun", selection_mode="single-row",
            key="students_table",
            column_config={
                "student_code": "ID", "name": "Student", "class_group": "Class",
                "predicted_score": st.column_config.NumberColumn("Score", format="%.1f"),
                "predicted_grade": st.column_config.TextColumn("Grade", width=50),
                "pass_probability": st.column_config.ProgressColumn("Pass chance", min_value=0, max_value=1,
                                                                    format="percent", width=130),
                "risk_level": st.column_config.TextColumn("Risk", width=70)})
        st.download_button("Export to CSV", view.to_csv(index=False).encode(), "students.csv", "text/csv",
                           icon=":material/download:")

rows = sel.selection.rows if sel and sel.selection else []
code = view.iloc[rows[0]]["student_code"] if rows else (view.iloc[0]["student_code"] if len(view) else None)

with detail_col:
    if code is None:
        st.info("No students match the filters.")
    else:
        rec = df[df["student_code"] == code].iloc[0]
        student = {f: rec[f] for f in FEATURES}
        current = predict_one(bundle, student)
        with st.container(border=True):
            st.markdown(f'<div class="sec">🧑‍🎓 {rec["name"]}</div><div class="muted">{code} · class '
                        f'{rec["class_group"] or "-"} · updated {str(rec["updated_at"])[:16].replace("T", " ")}</div>',
                        unsafe_allow_html=True)
            st.write("")
            m1, m2, m3 = st.columns(3)
            m1.metric("Score", f"{current['predicted_score']:.1f}",
                      f"{current['predicted_score'] - rec['predicted_score']:+.1f} vs saved"
                      if abs(current['predicted_score'] - rec['predicted_score']) >= 0.05 else None)
            m2.metric("Pass chance", pct(current["pass_probability"]))
            m3.metric("Grade", current["predicted_grade"])
            st.markdown(f'Risk: {pill(current["risk_level"])} &nbsp; Result: {pill(current["predicted_result"])}',
                        unsafe_allow_html=True)

            with st.expander("Profile", expanded=False):
                st.dataframe({"Factor": [LABELS[f] for f in FEATURES], "Value": [str(student[f]) for f in FEATURES]},
                             hide_index=True, width="stretch")
            hist = history(code)
            if len(hist) > 1:
                h = hist.iloc[::-1]
                fig = go.Figure(go.Scatter(x=h["created_at"], y=h["predicted_score"], mode="lines+markers",
                                           line=dict(color=INDIGO, width=3)))
                fig.add_hline(y=60, line_dash="dot", line_color="#EF4444")
                fig.update_layout(title="Score history", yaxis_range=[0, 100])
                chart(fig, 220)
            else:
                st.caption(f"Prediction history: {len(hist)} record(s). Re-assess the student to track progress.")

            plan, improved = action_plan(bundle, student)
            pdf = student_report(rec["name"], code, student, current, explain(bundle, student), plan, improved,
                                 bundle["meta"])
            b1, b2 = st.columns(2)
            b1.download_button("PDF report", pdf, f"{code}_report.pdf", "application/pdf",
                               icon=":material/picture_as_pdf:", width="stretch")
            if b2.button("Edit / re-assess", icon=":material/edit:", width="stretch"):
                for k in [k for k in st.session_state if k.startswith("p_")]:
                    del st.session_state[k]
                st.session_state["edit_student"] = code
                st.switch_page("views/predict.py")
            b3, b4 = st.columns(2)
            if b3.button("Re-score", icon=":material/refresh:", width="stretch"):
                upsert_student(code, rec["name"], student, current, class_group=rec["class_group"], notes=rec["notes"],
                               source="rescore", model_version=bundle["meta"].get("version"))
                st.toast("Prediction refreshed", icon="🔄")
                st.rerun()
            with b4.popover("Delete", icon=":material/delete:", width="stretch"):
                st.write(f"Delete **{rec['name']}** ({code})? This cannot be undone.")
                if st.button("Yes, delete", type="primary", key="confirm_delete"):
                    delete_student(code)
                    st.toast(f"Deleted {code}", icon="🗑️")
                    st.rerun()
footer()
