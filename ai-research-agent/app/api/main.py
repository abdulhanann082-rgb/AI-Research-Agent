"""FastAPI backend. Run: uvicorn app.api.main:app --reload"""
import logging

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response

from app.agent.chat import answer_followup
from app.config import ConfigError, settings
from app.models import ChatRequest
from app.reports.pdf_export import markdown_to_pdf
from app.services import jobs
from app.tools.documents import DocumentError, extract_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="AI Research Agent", version="2.0.0")


def _job_or_404(job_id: str) -> jobs.Job:
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Research job not found")
    return job


def _done_job(job_id: str) -> jobs.Job:
    job = _job_or_404(job_id)
    if job.status != "done":
        raise HTTPException(409, "Report is not ready yet")
    return job


@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": bool(settings.openai_api_key)}


@app.post("/research", status_code=202)
async def start_research(
    background: BackgroundTasks,
    query: str = Form(...),
    max_subquestions: int = Form(4),
    enable_critic: bool = Form(True),
    files: list[UploadFile] = File(default=[]),
):
    """Start a research job. Optionally attach PDF/DOCX/TXT/MD files as extra sources."""
    try:
        settings.require_llm_key()
    except ConfigError as exc:
        raise HTTPException(500, str(exc))

    query = query.strip()
    if not 5 <= len(query) <= 1000:
        raise HTTPException(422, "Query must be between 5 and 1000 characters")
    if not 1 <= max_subquestions <= 8:
        raise HTTPException(422, "max_subquestions must be between 1 and 8")

    files = [f for f in files if f.filename]
    if len(files) > settings.max_upload_files:
        raise HTTPException(400, f"Upload at most {settings.max_upload_files} files")

    documents: list[dict] = []
    for f in files:
        data = await f.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"{f.filename} is larger than {settings.max_upload_mb} MB")
        try:
            documents.append({"name": f.filename, "text": extract_text(f.filename, data)})
        except DocumentError as exc:
            raise HTTPException(400, str(exc))

    job = jobs.create_job(query, [d["name"] for d in documents])
    background.add_task(jobs.run_job, job.id, max_subquestions, documents, enable_critic)
    return {"job_id": job.id}


@app.get("/research/{job_id}")
def get_research(job_id: str):
    return jobs.job_dict(_job_or_404(job_id))


@app.get("/research/{job_id}/report.md", response_class=PlainTextResponse)
def download_markdown(job_id: str):
    return PlainTextResponse(_done_job(job_id).report, media_type="text/markdown")


@app.get("/research/{job_id}/report.pdf")
def download_pdf(job_id: str):
    job = _done_job(job_id)
    try:
        pdf = markdown_to_pdf(job.report)
    except Exception as exc:
        raise HTTPException(500, f"PDF export failed: {exc}")
    return Response(
        pdf, media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="research_{job_id}.pdf"'},
    )


@app.post("/research/{job_id}/chat")
def chat(job_id: str, req: ChatRequest):
    job = _job_or_404(job_id)
    if job.status != "done":
        raise HTTPException(409, "Finish the research before asking follow-ups")
    try:
        answer = answer_followup(job.id, req.message, job.report, job.chat)
    except Exception as exc:
        raise HTTPException(502, f"LLM error: {exc}")
    job.chat += [{"role": "user", "content": req.message}, {"role": "assistant", "content": answer}]
    return {"answer": answer}
