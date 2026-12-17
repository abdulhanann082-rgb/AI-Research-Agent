"""Streamlit UI. Run: streamlit run frontend/streamlit_app.py"""
import os
import time

import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("API_KEY", "")

st.set_page_config(page_title="AI Research Agent", page_icon="🔎", layout="wide")
st.title("🔎 AI Research Agent")
st.caption("Plan → Search → Analyze (RAG) → Report → Critic review → PDF")

for key, default in {"job_id": None, "chat": []}.items():
    st.session_state.setdefault(key, default)


def api(method: str, path: str, **kw):
    try:
        headers = {"X-API-Key": API_KEY} if API_KEY else {}
        r = requests.request(method, f"{API}{path}", headers=headers, timeout=300, **kw)
        r.raise_for_status()
        return r
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc
        st.error(f"API error: {detail}")
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API}. Is uvicorn running? ({exc})")
    return None


with st.sidebar:
    st.header("Settings")
    depth = st.slider("Research depth (sub-questions)", 1, 8, 4)
    use_critic = st.checkbox("Critic review (better quality, slower)", value=True,
                             help="A reviewer agent checks the report and can trigger one more research round.")
    if st.button("New research"):
        st.session_state.job_id, st.session_state.chat = None, []
        st.rerun()

query = st.text_area("Research topic or question", height=100,
                     placeholder="e.g. What is the current state of solid-state batteries for EVs?")
uploads = st.file_uploader(
    "Optional: upload your own documents (PDF, Word, TXT, MD) — they are used as sources together with web results",
    type=["pdf", "docx", "txt", "md"], accept_multiple_files=True,
)

if st.button("Start research", type="primary", disabled=len(query.strip()) < 5):
    files = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploads]
    r = api("POST", "/research",
            data={"query": query.strip(), "max_subquestions": depth, "enable_critic": str(use_critic).lower()},
            files=files or None)
    if r:
        st.session_state.job_id, st.session_state.chat = r.json()["job_id"], []

job_id = st.session_state.job_id
if job_id:
    box = st.empty()
    while True:
        r = api("GET", f"/research/{job_id}")
        if not r:
            break
        job = r.json()
        with box.container():
            st.progress({"queued": 0.02, "running": 0.5, "done": 1.0, "failed": 1.0}[job["status"]],
                        text=f"{job['status'].title()}: {job['progress']}")
            if job["plan"]:
                with st.expander("Research plan", expanded=job["status"] != "done"):
                    for i, q in enumerate(job["plan"], 1):
                        st.write(f"{i}. {q}")
        if job["status"] in ("done", "failed"):
            break
        time.sleep(2)

    if r:
        for err in job["errors"]:
            st.warning(err)
        if job["status"] == "done":
            tab_report, tab_sources, tab_chat = st.tabs(["📄 Report", "🔗 Sources", "💬 Ask follow-ups"])
            with tab_report:
                crit = job.get("critique") or {}
                if crit:
                    label = "✅ Approved by critic" if crit.get("approved") else "⚠️ Critic flagged issues"
                    if job["revisions"]:
                        label += f" · {job['revisions']} extra research round(s) done"
                    with st.expander(f"🧐 Quality review: {label}"):
                        for issue in crit.get("issues", []):
                            st.write(f"- {issue}")
                        if not crit.get("issues"):
                            st.write("No issues reported.")
                st.markdown(job["report"])

                pdf_key = f"pdf_{job_id}"
                if pdf_key not in st.session_state:
                    rp = api("GET", f"/research/{job_id}/report.pdf")
                    st.session_state[pdf_key] = rp.content if rp else None
                c1, c2 = st.columns(2)
                if st.session_state[pdf_key]:
                    c1.download_button("⬇️ Download PDF", st.session_state[pdf_key],
                                       file_name=f"research_{job_id}.pdf", mime="application/pdf")
                c2.download_button("⬇️ Download Markdown", job["report"],
                                   file_name=f"research_{job_id}.md", mime="text/markdown")
            with tab_sources:
                for s in job["sources"]:
                    if s.get("type") == "document":
                        st.markdown(f"**[S{s['id']}]** 📄 {s['title']} _(uploaded document)_")
                    else:
                        st.markdown(f"**[S{s['id']}]** [{s['title'] or s['url']}]({s['url']})")
                    st.caption(s["snippet"])
            with tab_chat:
                for m in job["chat"] or st.session_state.chat:
                    st.chat_message(m["role"]).write(m["content"])
                if prompt := st.chat_input("Ask about this research…"):
                    st.chat_message("user").write(prompt)
                    with st.spinner("Thinking…"):
                        resp = api("POST", f"/research/{job_id}/chat", json={"message": prompt})
                    if resp:
                        st.chat_message("assistant").write(resp.json()["answer"])
                        st.session_state.chat += [{"role": "user", "content": prompt},
                                                  {"role": "assistant", "content": resp.json()["answer"]}]
