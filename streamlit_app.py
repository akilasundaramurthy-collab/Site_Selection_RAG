"""Start locally with .venv/bin/streamlit run streamlit_app.py."""
import streamlit as st

from siteselect.ui.layout import layout
from siteselect.ui.views import chat, dashboard, knowledge, playground

st.set_page_config(page_title="SiteSelect Knowledge Assistant", page_icon=":material/location_on:",
                   layout="wide", initial_sidebar_state="auto")
page, live = layout()
if page == "Chat Assistant":
    chat(live)
elif page == "Knowledge Base":
    knowledge()
elif page == "RAG Playground":
    playground(live)
else:
    dashboard()
