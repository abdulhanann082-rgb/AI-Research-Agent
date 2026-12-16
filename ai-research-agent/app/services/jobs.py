"""In-memory job tracking + background runner (report files persisted to disk)."""
import logging
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from app.agent.graph import research_graph
from app.config import settings

log = logging.getLogger(__name__)

# Label shown while the *next* step runs (updates arrive after a node finishes)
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
    status: str = "queued"  # queued | running | done | failed
    progress: str = "Queued"
    plan: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    report: str = ""
    critique: dict = field(default_factory=dict)
    revisions: int = 0
    errors: list[str] = field(default_factory=list)
    chat: list[dict] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def create_job(query: str, doc_names: list[str]) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], query=query, documents=doc_names)
    with _lock:
        _jobs[job.id] = job
    return job


def get_job(job_id: str) -> Job | None:
    return _jobs.get(job_id)


def job_dict(job: Job) -> dict:
    return asdict(job)


def _next_label(node: str, out: dict, enable_critic: bool) -> str:
    if node == "write_report":
        return "Reviewing report quality" if enable_critic else "Finalizing"
    if node == "critic":
        return "Researching gaps found by reviewer" if out.get("critique", {}).get("will_revise") else "Finalizing"
    return NEXT_STEP.get(node, "Working")


def run_job(job_id: str, max_subquestions: int, documents: list[dict], enable_critic: bool) -> None:
    job = _jobs[job_id]
    job.status = "running"
    job.progress = "Reading uploaded documents" if documents else "Planning research steps"
    config = {"configurable": {"thread_id": job.id}}
    init = {
        "session_id": job.id, "query": job.query, "max_subquestions": max_subquestions,
        "documents": documents, "enable_critic": enable_critic, "iteration": 0,
    }
    try:
        for update in research_graph.stream(init, config, stream_mode="updates"):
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
                    job.revisions = out.get("iteration", job.revisions)
                job.progress = _next_label(node, out, enable_critic)
        (settings.reports_dir / f"{job.id}.md").write_text(job.report, encoding="utf-8")
        job.status, job.progress = "done", "Complete"
    except Exception as exc:
        log.exception("Job %s failed", job_id)
        job.status, job.progress = "failed", "Failed"
        job.errors.append(str(exc))
