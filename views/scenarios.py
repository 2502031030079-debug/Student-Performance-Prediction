"""Scenario Studio: compare a student's current profile with an improvement scenario."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.config import DEFAULT_STUDENT, FEATURE_SPEC, FEATURES, LABELS, PASS_MARK
from core.db import list_students
from core.ml import predict_one, what_if
from core.ui import (GREEN, INDIGO, RED, SLATE, callout, chart, footer, get_bundle, kpi, page_header, pct, pill,
                     section)

bundle = get_bundle()
page_header("🎛️", "Scenario Studio",
            "Pick a student, change their habits, and see the predicted effect before it happens.")

students = list_students()
options = ["Example: at-risk student", "Example: average student"] + [
    f"{r.student_code} · {r.name}" for r in students.itertuples()]
EXAMPLES = {
    "Example: at-risk student": dict(DEFAULT_STUDENT, study_hours_per_week=6.0, attendance_percent=70.0,
                                     previous_exam_score=50, assignments_completed=3, sleep_hours=5.0),
    "Example: average student": dict(DEFAULT_STUDENT),
}

top = st.columns([2, 1])
choice = top[0].selectbox("Student", options, help="Students come from the records database.")
if choice in EXAMPLES:
    base = EXAMPLES[choice]
else:
    row = students[students["student_code"] == choice.split(" · ")[0]].iloc[0]
    base = {f: row[f] for f in FEATURES}

# reset scenario sliders when the student changes
if st.session_state.get("sc_student") != choice or "sc_study_hours_per_week" not in st.session_state:
    st.session_state["sc_student"] = choice
    for f in ["study_hours_per_week", "attendance_percent", "assignments_completed", "sleep_hours"]:
        spec = FEATURE_SPEC[f]
        st.session_state[f"sc_{f}"] = (int if float(spec.step).is_integer() else float)(base[f])
    st.session_state["sc_tutoring"] = base["tutoring"]

before = predict_one(bundle, base)

left, right = st.columns([1, 1.5], gap="large")
with left:
    with st.container(border=True):
        section("Change the plan", "🛠️")
        st.caption("Sliders start at the student's current values.")
        scenario = dict(base)
        for f in ["study_hours_per_week", "attendance_percent", "assignments_completed", "sleep_hours"]:
            spec = FEATURE_SPEC[f]
            cast = int if float(spec.step).is_integer() else float
            scenario[f] = st.slider(f"{spec.label}  ·  now {base[f]:g}", cast(spec.min), cast(spec.max),
                                    step=cast(spec.step), key=f"sc_{f}")
        scenario["tutoring"] = st.segmented_control("Private tutoring", ["Yes", "No"], key="sc_tutoring") or base["tutoring"]
        if st.button("Reset to current values", icon=":material/restart_alt:"):
            st.session_state.pop("sc_student", None)
            st.rerun()

after = predict_one(bundle, scenario)
d_score = after["predicted_score"] - before["predicted_score"]
d_prob = after["pass_probability"] - before["pass_probability"]

with right:
    a, b, c = st.columns(3)
    a.markdown(kpi("Current score", f"{before['predicted_score']:.1f}",
                   f"{pill(before['risk_level'])} &nbsp;pass {pct(before['pass_probability'])}", "📍", "indigo"),
               unsafe_allow_html=True)
    b.markdown(kpi("Scenario score", f"{after['predicted_score']:.1f}",
                   f"{pill(after['risk_level'])} &nbsp;pass {pct(after['pass_probability'])}", "🚀",
                   "green" if d_score >= 0 else "red"), unsafe_allow_html=True)
    c.markdown(kpi("Change", f"{d_score:+.1f}", f"pass chance {d_prob:+.0%} · grade "
                   f"{before['predicted_grade']} → {after['predicted_grade']}", "📈",
                   "green" if d_score > 0 else "red" if d_score < 0 else "indigo"), unsafe_allow_html=True)
    st.write("")
    if before["predicted_result"] == "Fail" and after["predicted_result"] == "Pass":
        callout("🎉 <b>This plan turns a predicted fail into a pass.</b>", "ok")
    elif after["predicted_result"] == "Fail":
        callout(f"🚨 Still predicted to fail. The score needs to reach {PASS_MARK}; try increasing study hours "
                "or completing more assignments.", "bad")
    elif d_score > 0:
        callout("✅ This plan improves the predicted outcome.", "ok")
    else:
        callout("ℹ️ Adjust the sliders on the left to build an improvement plan.", "info")

    with st.container(border=True):
        changed = [f for f in FEATURES if scenario[f] != base[f]]
        cats = ["Predicted score", "Pass chance (%)"]
        fig = go.Figure()
        fig.add_bar(x=cats, y=[before["predicted_score"], before["pass_probability"] * 100], name="Current",
                    marker_color="#CBD5E1", text=[f"{before['predicted_score']:.1f}", pct(before["pass_probability"])],
                    textposition="outside")
        fig.add_bar(x=cats, y=[after["predicted_score"], after["pass_probability"] * 100], name="Scenario",
                    marker_color=INDIGO, text=[f"{after['predicted_score']:.1f}", pct(after["pass_probability"])],
                    textposition="outside", cliponaxis=False)
        fig.add_hline(y=PASS_MARK, line_dash="dot", line_color=RED, annotation_text="Pass mark")
        fig.update_layout(barmode="group", yaxis_range=[0, 112], title="Current vs scenario" +
                          (f" · changed: {', '.join(LABELS[f] for f in changed)}" if changed else ""))
        chart(fig, 320)

st.write("")
with st.container(border=True):
    section("Explore one factor in detail", "🔬")
    f1, f2 = st.columns([1, 3])
    feat = f1.radio("Factor", ["study_hours_per_week", "attendance_percent", "assignments_completed",
                               "sleep_hours", "previous_exam_score"], format_func=lambda f: LABELS[f])
    spec = FEATURE_SPEC[feat]
    grid = np.linspace(spec.min, spec.max, 41)
    curve = what_if(bundle, scenario, feat, grid)
    fig = go.Figure()
    fig.add_scatter(x=curve[feat], y=curve["score"], name="Predicted score", line=dict(color=INDIGO, width=3))
    fig.add_scatter(x=curve[feat], y=curve["pass_probability"] * 100, name="Pass chance (%)", yaxis="y2",
                    line=dict(color=GREEN, width=3, dash="dash"))
    fig.add_hline(y=PASS_MARK, line_dash="dot", line_color=RED, annotation_text="Pass mark")
    fig.add_vline(x=scenario[feat], line_dash="dot", line_color=SLATE, annotation_text="Scenario")
    passing = curve[curve["pass_probability"] >= 0.5]
    fig.update_layout(title=f"Effect of {spec.label.lower()} (other factors from the scenario)",
                      xaxis_title=spec.label, yaxis=dict(title="Predicted score", range=[0, 100], dtick=20),
                      yaxis2=dict(title="Pass chance (%)", overlaying="y", side="right", range=[0, 100], dtick=20,
                                  showgrid=False))
    with f2:
        chart(fig, 380)
    if not passing.empty and after["predicted_result"] == "Fail" and feat != "sleep_hours":
        f1.markdown(f'<div class="callout info">Reaching about <b>{passing.iloc[0][feat]:.0f}</b> would make a '
                    'pass more likely than not.</div>', unsafe_allow_html=True)
footer()
