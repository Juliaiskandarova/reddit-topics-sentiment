import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Reddit: technologies and sentiment", layout="wide")
d = pd.read_csv("dashboard/agg.csv")
d["date"] = pd.PeriodIndex(d["quarter"], freq="Q").to_timestamp()

st.title("r/learnprogramming and r/datascience: technologies and sentiment in titles")
st.caption("Posts 2021–2024 (Arctic Shift). Analysis by titles; sentiment by a transformer "
           "model with moderate accuracy (see README).")

METRICS = {
    "Share of all titles mentioning the technology, %": "share",
    "Share of negative-tone titles, %": "neg",
    "Share of positive-tone titles, %": "pos",
}
metric_name = st.sidebar.radio("Metric", list(METRICS))
metric = METRICS[metric_name]
subs = st.sidebar.multiselect("Community", sorted(d.subreddit.unique()),
                              default=sorted(d.subreddit.unique()))
techs_all = sorted(d.tech.unique())
options = [t for t in techs_all if t != "all"] if metric == "share" else techs_all
default = [t for t in ["ai_llm", "python"] if t in options]
techs = st.sidebar.multiselect("Technology", options, default=default)
y0, y1 = st.sidebar.slider("Years", 2021, 2024, (2021, 2024))

p = d[d.subreddit.isin(subs) & d.tech.isin(techs)
      & d.date.dt.year.between(y0, y1)].copy()
if metric == "share":
    p["value"] = p["n"] / p["total"] * 100
else:
    p["value"] = p[metric] / p["n"] * 100
p = p[p["n"] >= 30]

rule = alt.Chart(pd.DataFrame({"date": [pd.Timestamp("2022-11-30")]})).mark_rule(
    strokeDash=[4, 4], color="gray").encode(x="date:T")

if p.empty:
    st.info("Choose at least one community and one technology.")
for col, s in zip(st.columns(max(len(subs), 1)), subs):
    with col:
        st.subheader(s)
        g = p[p.subreddit == s]
        chart = alt.Chart(g).mark_line(point=True).encode(
            x=alt.X("date:T", title=""),
            y=alt.Y("value:Q", title=metric_name),
            color="tech:N",
            tooltip=["quarter", "tech", alt.Tooltip("value:Q", format=".2f"), "n"],
        )
        st.altair_chart((chart + rule).properties(height=350), use_container_width=True)

st.caption("Dotted line: ChatGPT release (Nov 2022). Sentiment shares for technologies with "
           "few titles are noisy; points with fewer than 30 titles are hidden.")
with st.expander("Data table"):
    st.dataframe(p.sort_values(["subreddit", "tech", "date"]))