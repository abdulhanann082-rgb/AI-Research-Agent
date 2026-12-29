from fastapi.testclient import TestClient

from app.api import main
from app.services import jobs


def _fake_run(job_id, max_sub, documents, enable_critic):
    job = jobs.get_job(job_id)
    job.report = "# Research Report: T\n\n## Executive Summary\nHello [S1]\n"
    job.status = "done"
    job._docs = documents  # captured for assertions


def test_upload_and_pdf_export(monkeypatch):
    monkeypatch.setattr(jobs, "run_job", _fake_run)
    monkeypatch.setattr(main.settings.__class__, "openai_api_key", "sk-test", raising=False)
    c = TestClient(main.app)
    r = c.post(
        "/research",
        data={"query": "Benefits of solar energy", "max_subquestions": "2", "enable_critic": "true"},
        files=[("files", ("notes.txt", b"Some useful internal notes about solar panels.", "text/plain"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    assert c.get(f"/research/{job_id}").json()["documents"] == ["notes.txt"]
    pdf = c.get(f"/research/{job_id}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert c.get(f"/research/{job_id}/report.md").status_code == 200


def test_bad_upload_and_short_query(monkeypatch):
    monkeypatch.setattr(jobs, "run_job", _fake_run)
    c = TestClient(main.app)
    bad = c.post("/research", data={"query": "A valid long query"},
                 files=[("files", ("x.exe", b"abc", "application/octet-stream"))])
    assert bad.status_code == 400
    assert c.post("/research", data={"query": "hi"}).status_code == 422
    assert c.post("/research", data={"query": "A valid long query"}).status_code == 202  # no files is fine



def test_chat_history_is_limited_to_50_messages(monkeypatch):
    monkeypatch.setattr(
        main,
        "answer_followup",
        lambda *args, **kwargs: "Test answer"
    )

    c = TestClient(main.app)

    job = jobs.Job(
        id="test_chat_history_50",
        query="Test research query",
        status="done",
        report="# Test Report"
    )

    # Add 60 existing messages
    job.chat = [
        {"role": "user", "content": f"Old message {i}"}
        for i in range(60)
    ]

    monkeypatch.setattr(
        jobs,
        "get_job",
        lambda job_id: job if job_id == job.id else None
    )

    response = c.post(
        f"/research/{job.id}/chat",
        json={"message": "New test question"}
    )

    assert response.status_code == 200
    assert len(job.chat) == 50

    # Latest messages should be retained
    assert job.chat[-2]["content"] == "New test question"
    assert job.chat[-1]["content"] == "Test answer"
