from html import escape
import streamlit as st

from siteselect.evaluation.freeze import PRIMARY
from siteselect.ingestion.corpus import load_release
from siteselect.retrieval.core import Options
from siteselect.ui import service
from siteselect.ui.layout import hero
from siteselect.ui.reports import RUNS, download, read_run


def plain(text):
    st.html('<div style="white-space:pre-wrap;overflow-wrap:anywhere">' + escape(text) + '</div>')


def action(message, call, *args):
    try:
        with st.spinner(message):
            return call(*args)
    except service.SetupError as exc:
        st.warning(str(exc))
    except Exception:
        st.error("Request failed. Check provider access, network and the verified local release. "
                 "No automatic retry was made.")


def show_result(result):
    answer = next(iter(result.answers.values()))
    with st.chat_message("user"):
        plain(result.question)
    with st.chat_message("assistant", avatar=":material/location_on:"):
        status = {"answer": "Cited answer", "refuse": "Unable to verify",
                  "clarify": "Clarification needed", "error": "Service error"}
        st.markdown("**" + status[answer.behavior] + "**")
        if answer.behavior == "error":
            st.error(answer.answer + " Check API access and local configuration.")
        else:
            plain(answer.answer)
        cited = {c.citation for c in answer.claims}
        times = result.timings_ms
        model = answer.model if answer.attempts else "No generation"
        st.caption(f"{model} · Retrieval {times['retrieval']:.0f} ms · "
                   f"Generation {times['generation']:.0f} ms · Total {times['total']:.0f} ms")
        if result.sources:
            with st.expander(f"Source excerpts · {len(cited)} cited / {len(result.sources)} retrieved"):
                for p in sorted(result.sources, key=lambda p: p.citation not in cited):
                    st.badge("Cited" if p.citation in cited else "Retrieved",
                             color="green" if p.citation in cited else "gray")
                    plain(p.citation + "  ·  " + p.title)
                    plain(p.body)
                    st.divider()


def reset():
    for key in ("history", "draft", "context"):
        st.session_state.pop(key, None)


def chat(live):
    ss = st.session_state
    history = ss.setdefault("history", [])
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    model = left.selectbox("Answer model", [PRIMARY.title(), "Gemini"]).lower()
    right.button("New chat", icon=":material/add:", on_click=reset, width="stretch")
    if not history:
        hero()
        st.html('<div class="eyebrow">Start with a question</div>')
        with st.container(key="examples"):
            for col, (icon, q) in zip(st.columns(3), [
                    ("schedule", "What is the follow-up interval?"),
                    ("assignment_turned_in", "Who accepts a handover package?"),
                    ("help", "Can I send it?")]):
                col.button(q, icon=f":material/{icon}:", width="stretch",
                           on_click=ss.update, args=({"draft": q},))
    else:
        for result in history:
            show_result(result)
    with st.form("composer", clear_on_submit=True, enter_to_submit=False):
        prompt = st.text_area("Your question", key="draft", max_chars=600, height=90,
                              placeholder="Ask about a fictional site selection procedure…")
        topics = {}
        if history:
            last = history[-1]
            cited = {c.citation for a in last.answers.values() for c in a.claims}
            topics = {p.citation: p.title for p in last.sources if p.citation in cited}
        context = None
        if topics:
            context = st.selectbox("Explicit follow-up reference", ["", *topics],
                                   format_func=lambda k: f"{k} {topics[k]}" if k else "Independent question",
                                   key=f"context_{len(history)}")
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.caption("Section search · Top 5 · Live requests enabled" if live else
                     "Offline · Try “Can I send it?” for local clarification.")
        submitted = right.form_submit_button("Ask", icon=":material/arrow_upward:",
                                             type="primary", width="stretch")
    if submitted:
        if not prompt.strip():
            st.warning("Enter a question first.")
            return
        query = prompt if not context else f"{prompt} (About {topics[context]} {context})"
        result = action("Checking the released guidance…", service.ask, query, model, live)
        if result:
            history.append(result)
            st.rerun()


def knowledge():
    sources = load_release()
    a, b, c = st.columns(3)
    a.metric("Released documents", len(sources))
    b.metric("Labeled sections", sum(len(s.sections) for s in sources))
    c.metric("Document types", len({s.metadata["document_type"] for s in sources}))
    for plan in service.plans():
        receipt = service.verified(plan)
        status = f"{receipt[0]} records verified {receipt[1]} UTC" if receipt else "Unverified"
        st.caption(f"{plan.namespace} · {status} · Saved receipt")
    st.subheader("Source register")
    term = st.text_input("Find a document", placeholder="Search by ID, title, owner or content")
    matches = {s.metadata["document_id"]: s for s in sources
               if term.strip().casefold() in (s.text + " " + s.metadata["owner"] + " "
                   + s.metadata["title"] + " " + s.metadata["document_id"]).casefold()}
    if not matches:
        st.info("No released documents match your search.")
        return
    st.dataframe([{"ID": k, "Title": s.metadata["title"], "Version": s.metadata["version"],
                   "Released": s.metadata["release_date"], "Owner": s.metadata["owner"]}
                  for k, s in matches.items()], hide_index=True, height=212)
    selected = st.selectbox("Read document", list(matches),
                            format_func=lambda k: k + " · " + matches[k].metadata["title"])
    source = matches[selected]
    with st.container(border=True):
        st.caption(source.metadata["source_file"])
        for section in source.sections:
            st.markdown("**" + section.label["section_title"] + "**")
            st.badge(section.label["citation"], color="green")
            plain(source.text[section.body:section.end])


def playground(live):
    st.caption("Compare candidate ranks and scores without generating an answer.")
    ready = False
    if live:
        try:
            service.settings_for("pinecone")
            ready = True
        except service.SetupError:
            st.info("Hosted reranking needs a configured Pinecone connection.")
    with st.form("search", enter_to_submit=False):
        query = st.text_input("Search query", max_chars=600, placeholder="Try handover acceptance")
        a, b, c = st.columns([2, 2, 1])
        strategy = a.selectbox("Chunking", ["section", "fixed"], format_func=str.title)
        mode = b.selectbox("Retrieval", ["keyword", "semantic", "hybrid"],
                           format_func=lambda v: "BM25 keyword" if v == "keyword" else v.title())
        k = c.selectbox("Top k", range(1, 11), index=4)
        rerank = st.toggle("Pinecone reranking", disabled=not ready, key=f"rerank_{ready}")
        st.caption("Depth 10 per channel · Only BM25 without reranking works offline.")
        submit = st.form_submit_button("Run search", icon=":material/search:", type="primary")
    if submit:
        st.session_state.pop("trace", None)
        if not query.strip():
            st.warning("Enter a search query.")
            return
        opts = Options(strategy, mode, k, rerank=ready and rerank)
        trace = action("Ranking candidates…", service.search, query, opts, live)
        if trace:
            st.session_state.trace = (query, trace)
    if "trace" not in st.session_state:
        st.info("Run a search to inspect retrieved passages and their scores.")
        return
    q, t = st.session_state.trace
    st.subheader("Last search")
    plain(q)
    o = t.options
    st.caption(f"{o.strategy} · {o.mode} · Top {o.top_k} · {len(t.candidates)} candidates · "
               f"{t.timings_ms['total']:.1f} ms · Reranking {t.rerank_status}")
    if not t.results:
        st.info("No matches. Try a document ID or a different phrase.")
        return
    order = {h.uid: n for n, h in enumerate(t.results, 1)}
    st.dataframe([{"Final": str(order.get(h.uid, "—")), "Source": h.metadata["document_id"],
                   "Location": "§" + h.metadata["section"] if o.strategy == "section" else
                   f"Chars {h.metadata['start']}–{h.metadata['end']}",
                   **{k + " rank": v for k, v in h.ranks.items()},
                   **{k + " score": round(v, 6) for k, v in h.scores.items()}}
                  for h in sorted(t.candidates, key=lambda h: order.get(h.uid, 99))], hide_index=True)
    for i, h in enumerate(t.results, 1):
        m = h.metadata
        with st.expander(f"{i} · {m['document_id']} v{m['version']} · {m['title']}", expanded=i == 1):
            st.caption(h.uid)
            st.caption(" · ".join(m.get("eligible_citations", [])) or "Partial window · no complete section")
            plain(m["text"])


def ratio(s, field):
    r = s.get(field)
    if not r or not r["denominator"]:
        return "—"
    suffix = f" ({r['missing']} missing)" if r["missing"] else ""
    return f"{r['numerator']}/{r['denominator']}" + suffix


def dashboard():
    if st.radio("Dataset", ["Development", "Holdout"], horizontal=True) == "Holdout":
        st.info("Holdout is locked. No holdout results have been loaded.")
        return
    reviewed = st.toggle("Include owner reviews", value=True)
    runs = {}
    for run, title in RUNS.items():
        try:
            runs[run] = read_run(run, reviewed)
        except (ValueError, OSError, KeyError, TypeError, IndexError):
            st.warning(f"{title} · Missing or inconsistent export.")
    if not runs:
        st.info("No verified development exports available.")
        return
    st.subheader("Experiment comparison")
    table = []
    for run, (_, s, _) in runs.items():
        t = s["latency_seconds"]
        table.append({"Run": RUNS[run], "Complete": ratio(s, "complete_retrieval"),
                      "Groups": ratio(s, "group_recall"), "Correct": ratio(s, "correctness"),
                      "Citations": ratio(s, "citation_correctness"), "Faithful": ratio(s, "faithfulness"),
                      "Fallback": ratio(s, "fallback"), "Errors": s["technical_errors"],
                      "p50 ms": round(t["median"] * 1000, 2) if t["n"] else None,
                      "p95 ms": round(t["p95"] * 1000, 2) if t["n"] else None})
    st.dataframe(table, hide_index=True)
    if all(k in runs for k in ("s8-a", "s8-b", "s8-c", "s8-d")):
        for k, col in zip(("s8-a", "s8-b", "s8-c", "s8-d"), st.columns(4)):
            summary = runs[k][1]
            rate = summary["complete_retrieval"]["rate"]
            if rate is not None:
                col.progress(rate, text=f"{k[-1].upper()} · {rate:.1%} complete")
    st.caption("A is the baseline. A–D measure retrieval only. A/B use saved vectors, C/D reuse "
               "dense candidates and E replays B’s evidence. Timings cover different steps. "
               "A dash means unmeasured. Missing scores are pending.")
    chosen = st.selectbox("Inspect run", list(runs), index=len(runs)-1, format_func=RUNS.get)
    version, s, rows = runs[chosen]
    st.caption(f"{chosen} · {version} · {s['count']} questions · "
               f"{s['latency_seconds']['n']} timed · {s['timeouts']} timeouts")
    if "correctness" in s:
        st.caption(f"Owner reviewed {s['human_reviewed']} · Provisional {s['provisional']} · "
                   f"Pending {s['pending']} · Clarify {ratio(s, 'clarify')} · Refuse {ratio(s, 'refuse')}")
    only = st.checkbox("Show failures and technical errors only", value=True)
    details = [{"Case": r["id"], "Route": r["behavior"], "Correct": r["correct"],
                "Review": r["review_status"] if r["mode"] == "full" else "—",
                "Issue": r["failure_reason"] or "—"} for r in rows if not only or r["failure_reason"]]
    if details:
        st.dataframe(details, hide_index=True)
    else:
        st.success("No recorded failures for this run.")
    st.download_button("Download sanitized CSV", download(rows), f"{chosen}-{version}.csv",
                       "text/csv", icon=":material/download:", on_click="ignore")
