"""Analytics: interactive exploration of the training dataset."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import CATEGORICAL, LABELS, NUMERIC, PASS_MARK
from core.ui import (RESULT_COLORS, chart, footer, get_data, kpi_row, page_header, section)

df = get_data()
page_header("📊", "Analytics", f"Explore the {len(df):,}-student training dataset. Filters apply to every chart.")

with st.container(border=True):
    section("Filters", "🔎")
    a, b, c, d = st.columns(4)
    gender = a.multiselect("Gender", sorted(df["gender"].unique()), placeholder="All")
    parent = b.multiselect("Parent education", ["High School", "Bachelor", "Master"], placeholder="All")
    tutoring = c.multiselect("Tutoring", ["Yes", "No"], placeholder="All")
    hours = d.slider("Study hours / week", 0.0, 40.0, (0.0, 40.0), 1.0)

view = df[df["study_hours_per_week"].between(*hours)]
for col, sel in [("gender", gender), ("parent_education", parent), ("tutoring", tutoring)]:
    if sel:
        view = view[view[col].isin(sel)]
if view.empty:
    st.warning("No students match these filters.")
    st.stop()

kpi_row([
    ("Students", f"{len(view):,}", f"{len(view) / len(df):.0%} of dataset", "👥", "indigo"),
    ("Average score", f"{view['final_score'].mean():.1f}", f"std {view['final_score'].std():.1f}", "🎯", "indigo"),
    ("Pass rate", f"{(view['result'] == 'Pass').mean():.0%}", f"pass mark {PASS_MARK}", "✅", "green"),
    ("Avg study hours", f"{view['study_hours_per_week'].mean():.1f}", "per week", "📚", "indigo"),
])
st.write("")

r1, r2 = st.columns(2)
with r1:
    with st.container(border=True):
        fig = px.histogram(view, x="final_score", color="result", nbins=40, color_discrete_map=RESULT_COLORS,
                           labels={"final_score": "Final score", "result": ""}, title="Final score distribution")
        fig.add_vline(x=PASS_MARK, line_dash="dot", line_color="#0F172A", annotation_text="Pass mark")
        fig.update_layout(bargap=.05)
        chart(fig, 360)
with r2:
    with st.container(border=True):
        x = st.selectbox("Compare final score with", [c for c in NUMERIC], index=0, format_func=lambda c: LABELS[c])
        fig = px.scatter(view, x=x, y="final_score", color="result", opacity=.55, color_discrete_map=RESULT_COLORS,
                         labels={x: LABELS[x], "final_score": "Final score", "result": ""},
                         title=f"{LABELS[x]} vs final score")
        m, b0 = np.polyfit(view[x], view["final_score"], 1)
        xs = np.linspace(view[x].min(), view[x].max(), 50)
        fig.add_scatter(x=xs, y=m * xs + b0, mode="lines", name=f"Trend ({m:+.2f} per unit)",
                        line=dict(color="#0F172A", width=2, dash="dash"))
        chart(fig, 300)

r3, r4 = st.columns(2)
with r3:
    with st.container(border=True):
        bands = pd.cut(view["study_hours_per_week"], [-0.1, 5, 10, 15, 20, 25, 40],
                       labels=["0-5", "5-10", "10-15", "15-20", "20-25", "25+"])
        rate = view.groupby(bands, observed=False)["result"].apply(lambda s: (s == "Pass").mean() * 100).reset_index()
        fig = px.bar(rate, x="study_hours_per_week", y="result", text_auto=".0f",
                     labels={"study_hours_per_week": "Study hours / week", "result": "Pass rate (%)"},
                     title="Pass rate by weekly study hours")
        fig.update_traces(marker_color="#4F46E5", textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_range=[0, 110])
        chart(fig, 360)
with r4:
    with st.container(border=True):
        cat = st.selectbox("Group by", CATEGORICAL, index=CATEGORICAL.index("parent_education"),
                           format_func=lambda c: LABELS[c])
        fig = px.box(view, x=cat, y="final_score", color=cat, labels={cat: LABELS[cat], "final_score": "Final score"},
                     title=f"Final score by {LABELS[cat].lower()}")
        fig.update_layout(showlegend=False)
        chart(fig, 300)

with st.container(border=True):
    corr = view[NUMERIC + ["final_score"]].corr().round(2)
    names = [LABELS.get(c, "Final score") for c in corr.columns]
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                               text=corr.values, texttemplate="%{text:.2f}", showscale=False))
    fig.update_layout(title="Correlation matrix (numeric features)", yaxis_autorange="reversed")
    chart(fig, 430)

with st.expander(f"🔎 Browse filtered data ({len(view):,} rows)"):
    st.dataframe(view, width="stretch", height=360, hide_index=True)
    st.download_button("Download filtered data", view.to_csv(index=False).encode(), "filtered_students.csv",
                       icon=":material/download:")
footer()
