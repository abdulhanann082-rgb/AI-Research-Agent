# 🔎 AI Research Agent

An agentic research assistant. Give it a topic (and optionally your own documents) and it **plans** the
research, **searches** the web, **indexes** everything in a vector database, **analyzes** the evidence with
RAG, writes a **sourced report**, has a **critic agent** review it (and research gaps if needed), and lets
you **download a PDF**. You can then ask follow-up questions about the report.

**Stack:** Python · LangChain · LangGraph · OpenAI-compatible LLMs (OpenAI, Ollama, ...) · ChromaDB (RAG) · FastAPI · Streamlit

## Features

- Task planning: the query is split into focused sub-questions (structured LLM output)
- Web search (Tavily or free DuckDuckGo) + page scraping
- **Document upload:** PDF, Word (.docx), TXT, MD files become first-class sources next to web results
- Vector DB + RAG: evidence is retrieved per sub-question and summarized with `[S#]` citations
- **Critic agent:** a reviewer checks coverage and unsupported claims; if gaps are found it triggers an
  extra research round (a real LangGraph loop), then the report is rewritten
- Hallucinated citation tags are stripped automatically; the reference list is built from real sources only
- **PDF export** (plus Markdown download)
- Follow-up chat with conversation history; live progress in the UI

## Architecture

```
Streamlit UI ──HTTP──▶ FastAPI ──background job──▶ LangGraph workflow

START → ingest → plan → research → analyze → write_report ──▶ END
        (uploaded   │       ▲                      │ (critic on)
         docs)      │       │                      ▼
                    │       └──── refine ◀──── critic (approved? → END)
                    └─ no sources found → graceful END
```

| Part | File |
|---|---|
| Graph / nodes / prompts | `app/agent/graph.py`, `nodes.py`, `prompts.py` |
| Search & scraping | `app/tools/search.py`, `scraper.py` |
| Document parsing | `app/tools/documents.py` |
| Vector store (Chroma, per session) | `app/rag/vector_store.py` |
| Report + PDF | `app/reports/formatter.py`, `pdf_export.py` |
| API / job runner | `app/api/main.py`, `app/services/jobs.py` |
| UI | `frontend/streamlit_app.py` |

## Setup (Windows / VS Code)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then edit .env
```

Run in two terminals (both with the venv activated):

```powershell
uvicorn app.api.main:app --reload
streamlit run frontend\streamlit_app.py
```

Open http://localhost:8501 (API docs: http://127.0.0.1:8000/docs).

## Configuration (`.env`)

OpenAI:
```
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```
Local Ollama (free):
```
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.1
EMBEDDING_MODEL=nomic-embed-text
```
Other options: `TAVILY_API_KEY` (better search), `MAX_SUBQUESTIONS`, `RESULTS_PER_QUERY`, `RETRIEVAL_K`,
`MAX_REVISIONS` (critic rounds, default 1), `MAX_UPLOAD_MB` (default 10), and the security settings below. Restart uvicorn after editing `.env`.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/research` | (send `X-API-Key` header when auth is on) multipart form: `query`, `max_subquestions`, `enable_critic`, `files[]` → `{job_id}` |
| GET | `/research/{id}` | status, progress, plan, sources, report, critique, errors |
| GET | `/research/{id}/report.pdf` | PDF download |
| GET | `/research/{id}/report.md` | Markdown download |
| POST | `/research/{id}/chat` | follow-up question (RAG + history) |
| GET | `/health` | liveness + config check |

## Security

| Risk | Protection |
|---|---|
| **SSRF** (scraper fetching internal URLs) | `app/tools/safe_http.py`: http(s) only, web ports only, no credentials in URLs; the hostname must resolve **only to public IPs** (blocks loopback, private ranges, `169.254.169.254` cloud metadata, CGNAT, multicast). Every redirect hop is re-validated, and the request is pinned to the validated IP (DNS-rebinding safe, TLS still verified against the real hostname). Responses are capped at 2 MB. |
| **Unauthenticated, costly API** | API keys via `X-API-Key` (`API_KEYS=alice:key,bob:key`). Jobs belong to the user who created them (others get 404). Per-user limits: research jobs/hour and /day, chat messages/minute, and max concurrent jobs. HTTP 429 with `Retry-After` when exceeded. |
| **Large uploads** | Checked **before** parsing: unauthenticated or oversized requests are rejected from the `Content-Length` header or cut off mid-stream (413). Files are then read in 1 MB chunks with a per-file cap; PDFs are limited to 300 pages. |
| Memory growth | Oldest finished jobs are evicted (`MAX_STORED_JOBS`); chat history is capped; job ids are 128-bit random. |

**Before exposing this to other people**

1. Set `API_KEYS` (generate keys with `python -c "import secrets; print(secrets.token_urlsafe(32))"`) and the same key as `API_KEY` for Streamlit. With no `API_KEYS` the API is open and logs a warning, which is fine for local use only.
2. Put it behind HTTPS (reverse proxy) and bind uvicorn to localhost.
3. Restrict **outbound** network access at the deployment layer (egress firewall / security group) as a second line of defence. Code-level checks are not a substitute.
4. Rate limits are per process and in memory. For several workers or servers, move them to Redis.

## Reliability notes

- LLM calls retry 3x; search falls back Tavily → DuckDuckGo; scrape failures fall back to snippets.
- A failing sub-question or a failing critic never kills the run; errors are shown in the UI.
- Scanned (image-only) PDFs have no text and are rejected with a clear message (OCR is not included).
- PDF export uses built-in fonts, so non-Latin text (e.g. Urdu, Chinese) is replaced by `?` in the PDF; the Markdown download keeps it.
- Job state is in memory (restart clears the list); reports are saved to `data/reports/`.

## Tests

```powershell
python -m pytest
```
Covers PDF export, document parsing, the upload API, and the full graph (including the critic loop) using a fake LLM — no API key needed.

## Ideas to extend
Parallel sub-question research, SQLite history, login/multi-user, Docker, LangSmith tracing, OCR for scanned PDFs.
