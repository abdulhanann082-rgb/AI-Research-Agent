"""In-memory job tracking + background runner (report files persisted to disk)."""
import logging
import secrets
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from app.agent.graph import research_graph
from app.config import settings
from app.rag.vector_store import delete_store

log = logging.getLogger(__name__)

NEXT_STEP = {
    "ingest": "Planning research steps",
    "plan": "Searching and collecting sources",
    "research": "Analyzing evidence",
    "analyze": "Writing report",
    "refine": "Searching and collecting sources",
    "no_sources": "Finalizing",
}


@dataclass
class Job:
    id: str
    query: str
    owner: str = "anonymous"
    status: str = "queued"
    progress: str = "Queued"
    plan: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    report: str = ""
    critique: dict = field(default_factory=dict)
    revisions: int = 0
    errors: list[str] = field(default_factory=list)
    chat: list[dict] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def _cleanup_job_artifacts(job_id: str) -> None:
    """Delete the Chroma collection and report file for an evicted job."""
    try:
        delete_store(job_id)
    except Exception:
        log.exception("Could not delete Chroma collection for job %s", job_id)

    try:
        report_path = settings.reports_dir / f"{job_id}.md"
        report_path.unlink(missing_ok=True)
    except OSError:
        log.exception("Could not delete report file for job %s", job_id)


def _prune_finished_jobs_locked() -> list[str]:
    """Remove excess completed jobs while the jobs lock is held."""
    excess = len(_jobs) - settings.max_stored_jobs

    if excess <= 0:
        return []

    finished = [
        jid
        for jid, item in _jobs.items()
        if item.status in ("done", "failed")
    ]

    evicted_ids = finished[:excess]

    for jid in evicted_ids:
        del _jobs[jid]

    return evicted_ids


def _cleanup_evicted_jobs(evicted_ids: list[str]) -> None:
    """Delete artifacts outside the jobs lock."""
    for jid in evicted_ids:
        _cleanup_job_artifacts(jid)


def create_job(
    query: str,
    doc_names: list[str],
    owner: str = "anonymous",
    evict: bool = True,
) -> Job | None:
    evicted_ids: list[str] = []

    with _lock:
        active = sum(
            1
            for item in _jobs.values()
            if item.owner == owner
            and item.status in ("queued", "running")
        )

        if active >= settings.max_concurrent_jobs:
            return None

        job = Job(
            id=secrets.token_hex(16),
            query=query,
            documents=doc_names,
            owner=owner,
        )

        _jobs[job.id] = job

        if evict:
            evicted_ids = _prune_finished_jobs_locked()

    _cleanup_evicted_jobs(evicted_ids)

    return job


def remove_job(job_id: str) -> bool:
    """Remove a newly created job that will not be started."""
    with _lock:
        job = _jobs.get(job_id)

        if job is None:
            return False

        if job.status != "queued":
            return False

        del _jobs[job_id]
        return True


def prune_jobs() -> None:
    """Enforce the stored-job limit and clean up evicted artifacts."""
    with _lock:
        evicted_ids = _prune_finished_jobs_locked()

    _cleanup_evicted_jobs(evicted_ids)


def get_job(job_id: str) -> Job | None:
    with _lock:
        return _jobs.get(job_id)


def count_active(owner: str) -> int:
    with _lock:
        return sum(
            1
            for item in _jobs.values()
            if item.owner == owner
            and item.status in ("queued", "running")
        )


def job_dict(job: Job) -> dict:
    data = asdict(job)
    data.pop("owner", None)
    return data


def _next_label(node: str, out: dict, enable_critic: bool) -> str:
    if node == "write_report":
        return "Reviewing report quality" if enable_critic else "Finalizing"

    if node == "critic":
        return (
            "Researching gaps found by reviewer"
            if out.get("critique", {}).get("will_revise")
            else "Finalizing"
        )

    return NEXT_STEP.get(node, "Working")


def run_job(
    job_id: str,
    max_subquestions: int,
    documents: list[dict],
    enable_critic: bool,
) -> None:
    job = get_job(job_id)

    if job is None:
        log.error("Job %s not found", job_id)
        return

    job.status = "running"
    job.progress = (
        "Reading uploaded documents"
        if documents
        else "Planning research steps"
    )

    config = {"configurable": {"thread_id": job.id}}

    init = {
        "session_id": job.id,
        "query": job.query,
        "max_subquestions": max_subquestions,
        "documents": documents,
        "enable_critic": enable_critic,
        "iteration": 0,
    }

    try:
        for update in research_graph.stream(
            init,
            config,
            stream_mode="updates",
        ):
            for node, out in update.items():
                out = out or {}

                if "sub_questions" in out:
                    job.plan = out["sub_questions"]

                if "sources" in out:
                    job.sources = out["sources"]

                if "errors" in out:
                    job.errors.extend(out["errors"])

                if "report" in out:
                    job.report = out["report"]

                if "critique" in out:
                    job.critique = out["critique"]

                if node == "refine":
                    job.revisions = out.get(
                        "iteration",
                        job.revisions,
                    )

                job.progress = _next_label(
                    node,
                    out,
                    enable_critic,
                )

        report_path = settings.reports_dir / f"{job.id}.md"
        report_path.write_text(job.report, encoding="utf-8")

        job.status = "done"
        job.progress = "Complete"

    except Exception as exc:
        log.exception("Job %s failed", job_id)
        job.status = "failed"
        job.progress = "Failed"
        job.errors.append(str(exc))