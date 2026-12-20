import base64
import re
from pathlib import Path
import streamlit as st

PAGES = {"Chat Assistant": "forum", "Knowledge Base": "library_books",
         "RAG Playground": "tune", "Evaluation Dashboard": "monitoring"}

PIN = """<path fill="#80e0c7" fill-rule="evenodd" d="M0 18Q-16 1 -16 -7A16 16 0 1 1 16 -7Q16 1 0 18M-7 -7A7 7 0 1 0 7 -7A7 7 0 1 0 -7 -7"/>"""


def illustrated(markup):
    def embed(match):
        svg = match.group().replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
        return '<img alt="" src="data:image/svg+xml;base64,' + base64.b64encode(svg.encode()).decode() + '">'
    st.html(re.sub(r"<svg .*?</svg>", embed, markup, flags=re.S))


def layout():
    st.html("<style>" + Path(__file__).with_name("style.css").read_text() + "</style>")
    ss = st.session_state
    ss.setdefault("page", next(iter(PAGES)))
    with st.sidebar:
        illustrated(f'''<div class="brand"><svg width="44" height="44" viewBox="-27 -29 54 54">
        <rect x="-27" y="-29" width="54" height="54" rx="15" fill="#104851"/>{PIN}
        </svg><div>SiteSelect<small>Knowledge Assistant</small></div></div>
        <div class="eyebrow">Workspace</div>''')
        for page, icon in PAGES.items():
            st.button(page, icon=f":material/{icon}:", width="stretch",
                      type="primary" if ss.page == page else "secondary",
                      on_click=ss.update, args=({"page": page},))
        st.divider()
        st.html('<div class="eyebrow">Connection</div>')
        live = st.toggle("Enable live requests", key="live")
        st.caption("Submitted queries may use paid services. Use fictional data only." if live else
                   "Offline · Local search and saved reports are available.")
    st.html('<div class="banner"><b>Training only</b> Fictional procedures · Not ICON guidance</div>')
    st.title(ss.page)
    return ss.page, live


def hero():
    contours = "".join(f'<ellipse cx="278" cy="113" rx="{i*12}" ry="{i*8}" '
                       'transform="rotate(-28 278 113)"/>' for i in range(1, 27))
    illustrated(f'''<div class="hero">
    <svg viewBox="0 0 380 210" preserveAspectRatio="xMidYMid slice">
    <g fill="none" stroke="#36727a" opacity=".6">{contours}</g>
    <path d="M30 200Q40 130 125 154T246 107T400 40" fill="none" stroke="#b8e7db" stroke-width="2" stroke-dasharray="4 6"/>
    <circle cx="125" cy="154" r="5" fill="#fff"/><circle cx="323" cy="55" r="5" fill="#fff"/>
    <g transform="translate(246,77) scale(1.65)">{PIN}</g></svg>
    <div class="copy"><div class="eyebrow">Site selection support</div>
    <strong>What would you like to know?</strong>
    Ask about a step, a role or a decision. Check each answer against the cited sections.</div></div>''')
