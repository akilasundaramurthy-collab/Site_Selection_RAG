"""Portable read-only aggregate dashboard for the sanitized source bundle."""
import csv
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="SiteSelect course summary", layout="wide")
st.caption("SiteSelect Knowledge Assistant / Fictional training only / Not ICON guidance")
st.title("Course summary")
st.caption("Saved measurements from the original project. This page makes no API calls.")
with (Path(__file__).resolve().parents[1]/'docs/evidence/metrics.csv').open() as f:
    rows = list(csv.DictReader(f))
reviews = st.toggle("Include owner decisions", value=True)
def choose(r):
    return r['edition'].startswith('review') == reviews or not r['correctness_denominator']
def metric(r, key):
    n, d, m = (r[key+'_'+x] for x in ('numerator','denominator','missing'))
    if not d:
        return '—'
    return f'{n}/{d}' + (f' ({m} missing)' if int(m) else '')
for stage,title in [('s8','Development'), ('s10','Holdout')]:
    st.subheader(title)
    selected=[r for r in rows if r['run'].startswith(stage) and choose(r)]
    st.dataframe([{'Run':r['run'], 'Complete':metric(r,'complete_retrieval'),
                   'Correct':metric(r,'correctness'), 'Citations':metric(r,'citation_correctness'),
                   'Faithfulness':metric(r,'faithfulness'), 'Fallback':metric(r,'fallback'),
                   'Median (s)':round(float(r['median_s']),4),'p95 (s)':round(float(r['p95_s']),4),
                   'Errors':int(r['errors'])} for r in selected], hide_index=True)
    if stage=='s8':
        st.caption("A fixed semantic, B section semantic, C hybrid, D reranked hybrid. E uses B’s saved evidence. A–D measure retrieval only.")
    else:
        st.caption("End-to-end graph time excludes judging. Q11 remains pending. Missing cases prevent a final rate. Faithfulness counts assessed claims.")
st.info("The assistant refused an ambiguous request instead of clarifying it. Across both sets it handled four of five fallback cases correctly.")
