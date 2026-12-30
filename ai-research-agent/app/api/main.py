"""FastAPI backend. Run: uvicorn app.api.main:app --reload"""
import logging
from typing import Annotated

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.responses import PlainTextResponse, Response

from app.agent.chat import answer_followup
from app.api.guards import RequestGuardMiddleware
from app.api.security import auth_enabled, current_user
from app.config import ConfigError, settings
from app.models import ChatRequest
from app.reports.pdf_export import markdown_to_pdf
from app.services import jobs
from app.services.limits import limiter
from app.tools.documents import DocumentError, extract_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

app = FastAPI(title="AI Research Agent", version="2.1.0")
app.add_middleware(RequestGuardMiddleware)

if not auth_enabled():
    log.warning(
        "API_KEYS is empty: the API is OPEN. Fine for local use; "
        "set API_KEYS before exposing it."
    )


def _rate_limit(
    user: str,
    bucket: str,
    limit: int,
    window_s: int,
    label: str,
) -> None:
    ok, retry = limiter.allow(bucket, user, limit, window_s)

    if not ok:
        raise HTTPException(
            429,
            f"Rate limit reached ({label}). Try again later.",
            headers={"Retry-After": str(retry)},
        )


def _owned_job(job_id: str, user: str) -> jobs.Job:
    job = jobs.get_job(job_id)

    if not job or job.owner != user:
        raise HTTPException(404, "Research job not found")

    return job


def _done_job(job_id: str, user: str) -> jobs.Job:
    job = _owned_job(job_id, user)

    if job.status != "done":
        raise HTTPException(409, "Report is not ready yet")

    return job


async def _read_limited(f: UploadFile, limit: int) -> bytes:
    """Read an upload in 1 MB chunks and stop as soon as the size limit is exceeded."""
    chunks, total = [], 0

    while chunk := await f.read(1024 * 1024):
        total += len(chunk)

        if total > limit:
            raise HTTPException(
                413,
                f"{f.filename} is larger than {settings.max_upload_mb} MB",
            )

        chunks.append(chunk)

    return b"".join(chunks)


@app.get("/health")
def health():
    return {"status": "ok", "auth_enabled": auth_enabled()}


@app.post("/research", status_code=202)
async def start_research(
    background: BackgroundTasks,
    user: str = Depends(current_user),
    query: str = Form(...),
    max_subquestions: int = Form(4),
    enable_critic: bool = Form(True),
    files: Annotated[list[UploadFile] | None, File()] = None,
):
    """Start a research job with optional uploaded documents."""

    # Step 1: Validate query
    query = query.strip()

    if not 5 <= len(query) <= 1000:
        raise HTTPException(
            422,
            "Query must be between 5 and 1000 characters",
        )

    if not 1 <= max_subquestions <= 8:
        raise HTTPException(
            422,
            "max_subquestions must be between 1 and 8",
        )

    # Step 2: Validate uploaded files
    files = [f for f in (files or []) if f.filename]

    if len(files) > settings.max_upload_files:
        raise HTTPException(
            400,
            f"Upload at most {settings.max_upload_files} files",
        )

    # Step 3: Read uploaded documents
    documents: list[dict] = []

    for f in files:
        data = await _read_limited(
            f,
            settings.max_upload_mb * 1024 * 1024,
        )

        try:
            documents.append({
                "name": f.filename,
                "text": extract_text(f.filename, data),
            })
        except DocumentError as exc:
            raise HTTPException(400, str(exc)) from exc

    # Step 4: Check API key after request validation
    try:
        settings.require_llm_key()
    except ConfigError:
        raise HTTPException(
            500,
            "LLM API key is not configured on the server",
        ) from None

    # Step 5: Create job and perform atomic concurrency check.
    # Do not evict stored jobs yet. Rate limits must pass first.
    doc_names = [d["name"] for d in documents]

    job = jobs.create_job(
        query,
        doc_names,
        owner=user,
        evict=False,
    )

    if job is None:
        raise HTTPException(
            status_code=429,
            detail="Maximum concurrent research jobs reached. Please try again later.",
        )

    # Step 6: Atomically check hourly and daily quotas.
    # If either limit fails, neither quota is consumed.
    allowed, retry = limiter.allow_many([
        (
            "research_hour",
            user,
            settings.rate_research_per_hour,
            3600,
        ),
        (
            "research_day",
            user,
            settings.rate_research_per_day,
            86400,
        ),
    ])

    if not allowed:
        jobs.remove_job(job.id)

        raise HTTPException(
            status_code=429,
            detail="Rate limit reached (research jobs). Try again later.",
            headers={"Retry-After": str(retry)},
        )

    # Step 7: Enforce stored-job limit after rate limits pass.
    jobs.prune_jobs()

    # Step 8: Start background task.
    background.add_task(
        jobs.run_job,
        job.id,
        max_subquestions,
        documents,
        enable_critic,
    )

    return {"job_id": job.id}


@app.get("/research/{job_id}")
def get_research(job_id: str, user: str = Depends(current_user)):
    return jobs.job_dict(_owned_job(job_id, user))


@app.get("/research/{job_id}/report.md", response_class=PlainTextResponse)
def download_markdown(job_id: str, user: str = Depends(current_user)):
    return PlainTextResponse(
        _done_job(job_id, user).report,
        media_type="text/markdown",
    )


@app.get("/research/{job_id}/report.pdf")
def download_pdf(job_id: str, user: str = Depends(current_user)):
    job = _done_job(job_id, user)

    try:
        pdf = markdown_to_pdf(job.report)
    except Exception:
        log.exception("PDF export failed for job %s", job.id)
        raise HTTPException(500, "PDF export failed") from None

    return Response(
        pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="research_{job_id}.pdf"',
        },
    )


@app.post("/research/{job_id}/chat")
def chat(job_id: str, req: ChatRequest, user: str = Depends(current_user)):
    job = _owned_job(job_id, user)

    if job.status != "done":
        raise HTTPException(
            409,
            "Finish the research before asking follow-ups",
        )

    _rate_limit(
        user,
        "chat_min",
        settings.rate_chat_per_minute,
        60,
        "chat messages per minute",
    )

    try:
        answer = answer_followup(
            job.id,
            req.message,
            job.report,
            job.chat,
        )
    except Exception:
        log.exception("LLM follow-up failed for job %s", job.id)
        raise HTTPException(
            502,
            "Unable to generate follow-up answer",
        ) from None

    job.chat += [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": answer},
    ]
    job.chat = job.chat[-50:]

    return {"answer": answer}