"""Predict: single-student prediction with explanation, action plan and reports."""
import json

import plotly.graph_objects as go
import streamlit as st

from core.config import DEFAULT_STUDENT, FEATURES, LABELS, PASS_MARK
from core.db import get_student, next_code, upsert_student
from core.ml import action_plan, explain, predict_one, sensitivity
from core.report import student_report
from core.ui import (GREEN, INDIGO, RED, callout, chart, esc, footer, get_bundle, kpi_row, page_header, pct,
                     score_gauge, section, student_inputs)

bundle = get_bundle()
page_header("🔮", "Predict student performance",
            "Enter a student's details. Results, explanations and an action plan update instantly.")

PROFILES = {
    "Custom": None,
    "High achiever": dict(study_hours_per_week=25.0, attendance_percent=95.0, previous_exam_score=82,
                          assignments_completed=10, sleep_hours=7.5, tutoring="Yes"),
    "Average": dict(study_hours_per_week=15.0, attendance_percent=85.0, previous_exam_score=65,
                    assignments_completed=6, sleep_hours=7.0, tutoring="No"),
    "At risk": dict(study_hours_per_week=6.0, attendance_percent=70.0, previous_exam_score=50,
                    assignments_completed=3, sleep_hours=5.0, tutoring="No"),
}

# Load a student sent from the Students page
if code := st.session_state.pop("edit_student", None):
    rec = get_student(code)
    if rec:
        for f in FEATURES:
            st.session_state[f"p_{f}"] = rec[f]
        st.session_state["p_name"], st.session_state["p_code"] = rec["name"], rec["student_code"]
        st.session_state["p_group"] = rec["class_group"]
        st.session_state["p_profile"] = None


def apply_profile():
    prof = PROFILES.get(st.session_state.get("p_profile"))
    if prof:
        for k, v in {**DEFAULT_STUDENT, **prof}.items():
            st.session_state[f"p_{k}"] = v


st.session_state.setdefault("p_code", next_code())
st.session_state.setdefault("p_name", "")
st.session_state.setdefault("p_group", "CS-A")

left, right = st.columns([1, 1.35], gap="large")
with left:
    with st.container(border=True):
        section("Student", "🧑‍🎓")
        a, b, c = st.columns([1.4, 1, 1])
        a.text_input("Full name", key="p_name", placeholder="e.g. Riya Sharma")
        b.text_input("Student ID", key="p_code")
        c.text_input("Class / group", key="p_group")
        st.segmented_control("Quick profile", list(PROFILES), key="p_profile", on_change=apply_profile,
                             help="Load an example student, then fine-tune any value.")
    with st.container(border=True):
        section("Academic & lifestyle factors", "📚")
        student = student_inputs("p", columns=2)

result = predict_one(bundle, student)
contrib = explain(bundle, student)
plan, improved = action_plan(bundle, student)
score, prob, risk = result["predicted_score"], result["pass_probability"], result["risk_level"]
tone = {"Low": "green", "Medium": "amber", "High": "red"}[risk]

with right:
    kpi_row([
        ("Score", f"{score:.1f}", "out of 100", "🎯", "indigo"),
        ("Grade", result["predicted_grade"], f"pass mark {PASS_MARK}", "🏅", "indigo"),
        ("Pass chance", pct(prob), f"{result['predicted_result']} predicted", "📊", "green" if prob >= .5 else "red"),
        ("Risk", risk, "from pass chance", "🛡️", tone),
    ], compact=True)
    st.write("")
    with st.container(border=True):
        g, msg = st.columns([1.1, 1])
        with g:
            chart(score_gauge(score, bundle["class_average"]), 270)
        with msg:
            st.write("")
            if result["predicted_result"] == "Pass" and risk == "Low":
                callout("✅ <b>On track.</b> This student is very likely to pass. Keep the current habits.", "ok")
            elif result["predicted_result"] == "Pass":
                callout("⚠️ <b>Borderline.</b> Predicted to pass, but with little margin. Small improvements "
                        "will make the result much safer.", "info")
            else:
                callout("🚨 <b>At risk of failing.</b> Early support is recommended. See the action plan below.", "bad")
            st.write("")
            if not plan.empty:
                st.markdown(f'<div class="muted">Following the action plan could raise the score to '
                            f'<b style="color:#059669">{improved["predicted_score"]:.1f}</b> '
                            f'(grade {improved["predicted_grade"]}) with a pass chance of '
                            f'<b>{pct(improved["pass_probability"])}</b>.</div>', unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🧠 Why this prediction?", "🚀 Action plan", "🎚️ Sensitivity"])
    with t1:
        top = contrib.head(7)
        other = contrib.iloc[7:].sum()
        labels = [LABELS[i] for i in top.index] + (["Other factors"] if len(contrib) > 7 else [])
        vals = list(top.values) + ([other] if len(contrib) > 7 else [])
        fig = go.Figure(go.Waterfall(
            orientation="h", measure=["absolute"] + ["relative"] * len(vals) + ["total"],
            y=["Average student"] + labels + ["This student"],
            x=[bundle["baseline"]] + vals + [0],
            text=[f"{bundle['baseline']:.1f}"] + [f"{v:+.1f}" for v in vals] + [f"{bundle['baseline'] + sum(vals):.1f}"],
            textposition="outside", cliponaxis=False,
            increasing={"marker": {"color": GREEN}}, decreasing={"marker": {"color": RED}},
            totals={"marker": {"color": INDIGO}}, connector={"line": {"color": "#CBD5E1"}}))
        lo = min(bundle["baseline"], bundle["baseline"] + sum(vals)) - 12
        fig.update_layout(title="From the average student to this prediction (marks)",
                          xaxis_range=[max(0, lo), min(100, max(bundle["baseline"], score) + 14)],
                          yaxis_autorange="reversed", showlegend=False)
        chart(fig, 400)
        st.caption("Each bar shows how many marks a factor adds (green) or removes (red) compared with an "
                   "average student. Values come directly from the linear model, so they add up exactly.")
    with t2:
        if plan.empty:
            callout("🌟 No major changes needed. This student's habits are already strong.", "ok")
        else:
            for i, r in plan.iterrows():
                st.markdown(f'<div class="action"><div class="n">{i + 1}</div><div class="t">{esc(r["action"])}'
                            f'<div class="muted">{LABELS[r["feature"]]}: {r["from"]} → {r["to"]}</div></div>'
                            f'<div class="g">+{r["score_gain"]:.1f} marks</div>'
                            f'<div class="p">pass chance {r["probability_gain"]:+.0%}</div></div>',
                            unsafe_allow_html=True)
            st.caption("Gains are estimated by the model one action at a time; combined effect shown above.")
    with t3:
        sens = sensitivity(bundle, student)
        fig = go.Figure()
        fig.add_bar(y=sens["label"], x=sens["down"], orientation="h", name="Lower", marker_color=RED,
                    hovertemplate="%{y}: %{x:+.1f} marks<extra>lower</extra>")
        fig.add_bar(y=sens["label"], x=sens["up"], orientation="h", name="Higher", marker_color=GREEN,
                    hovertemplate="%{y}: %{x:+.1f} marks<extra>higher</extra>")
        fig.update_layout(barmode="overlay", title="Score change if each factor moves 15% of its range",
                          xaxis_title="Change in predicted score (marks)")
        chart(fig, 380)

st.write("")
with st.container(border=True):
    a, b, c, d = st.columns([1.3, 1, 1, 1])
    a.markdown('<div class="sec">💾 Save & share</div><div class="muted">Store this student in the records '
               'database or download a report.</div>', unsafe_allow_html=True)
    name = st.session_state["p_name"].strip() or "Unnamed student"
    code = st.session_state["p_code"].strip() or next_code()
    if b.button("Save to records", type="primary", icon=":material/save:", width="stretch"):
        upsert_student(code, name, student, result, class_group=st.session_state["p_group"].strip(),
                       source="predict", model_version=bundle["meta"].get("version"))
        st.toast(f"Saved {name} ({code})", icon="✅")
    pdf = student_report(name, code, student, result, contrib, plan, improved, bundle["meta"])
    c.download_button("PDF report", pdf, f"{code}_report.pdf", "application/pdf", icon=":material/picture_as_pdf:",
                      width="stretch")
    d.download_button("JSON", json.dumps({"student_code": code, "name": name, "features": student,
                                          "prediction": result}, indent=2, default=float),
                      f"{code}.json", "application/json", icon=":material/data_object:", width="stretch")
footer()
