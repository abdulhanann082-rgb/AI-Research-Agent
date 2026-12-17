"""Auth, ownership isolation, rate limits, quotas and upload guards."""
import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.services import jobs, limits

KEYS = "alice:key-alice-0123456789abcdef,bob:key-bob-0123456789abcdef"
A = {"X-API-Key": "key-alice-0123456789abcdef"}
B = {"X-API-Key": "key-bob-0123456789abcdef"}
FORM = {"query": "Benefits of solar energy"}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    limits.limiter.reset()
    jobs._jobs.clear()
    monkeypatch.setattr(jobs, "run_job", lambda *a, **k: None)  # jobs stay "queued"
    monkeypatch.setattr(main.settings, "openai_api_key", "sk-test", raising=False)
    monkeypatch.setattr(main.settings, "max_concurrent_jobs", 100, raising=False)
    monkeypatch.setattr(main.settings, "api_keys_raw", "", raising=False)
    yield
    jobs._jobs.clear()


def client():
    return TestClient(main.app)


def test_open_mode_without_keys():
    c = client()
    assert c.post("/research", data=FORM).status_code == 202
    assert c.get("/health").json()["auth_enabled"] is False


def test_auth_required_when_keys_configured(monkeypatch):
    monkeypatch.setattr(main.settings, "api_keys_raw", KEYS, raising=False)
    c = client()
    assert c.get("/health").json()["auth_enabled"] is True
    assert c.post("/research", data=FORM).status_code == 401
    assert c.post("/research", data=FORM, headers={"X-API-Key": "wrong"}).status_code == 401
    ok = c.post("/research", data=FORM, headers=A)
    assert ok.status_code == 202
    jid = ok.json()["job_id"]
    assert c.get(f"/research/{jid}").status_code == 401
    assert c.get(f"/research/{jid}", headers=A).status_code == 200


def test_users_cannot_see_each_others_jobs(monkeypatch):
    monkeypatch.setattr(main.settings, "api_keys_raw", KEYS, raising=False)
    c = client()
    jid = c.post("/research", data=FORM, headers=A).json()["job_id"]
    job = jobs.get_job(jid)
    job.status, job.report = "done", "# R\n\nbody"
    assert c.get(f"/research/{jid}", headers=B).status_code == 404
    assert c.get(f"/research/{jid}/report.pdf", headers=B).status_code == 404
    assert c.get(f"/research/{jid}/report.md", headers=B).status_code == 404
    assert c.post(f"/research/{jid}/chat", json={"message": "hi"}, headers=B).status_code == 404
    assert c.get(f"/research/{jid}/report.pdf", headers=A).content.startswith(b"%PDF")
    assert "owner" not in c.get(f"/research/{jid}", headers=A).json()


def test_research_rate_limit(monkeypatch):
    monkeypatch.setattr(main.settings, "rate_research_per_hour", 2, raising=False)
    c = client()
    assert c.post("/research", data=FORM).status_code == 202
    assert c.post("/research", data=FORM).status_code == 202
    r = c.post("/research", data=FORM)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0


def test_rate_limit_is_per_user(monkeypatch):
    monkeypatch.setattr(main.settings, "api_keys_raw", KEYS, raising=False)
    monkeypatch.setattr(main.settings, "rate_research_per_hour", 1, raising=False)
    c = client()
    assert c.post("/research", data=FORM, headers=A).status_code == 202
    assert c.post("/research", data=FORM, headers=A).status_code == 429
    assert c.post("/research", data=FORM, headers=B).status_code == 202  # bob unaffected


def test_concurrent_job_quota(monkeypatch):
    monkeypatch.setattr(main.settings, "max_concurrent_jobs", 1, raising=False)
    c = client()
    assert c.post("/research", data=FORM).status_code == 202
    assert c.post("/research", data=FORM).status_code == 429  # first job still queued


def test_chat_rate_limit(monkeypatch):
    monkeypatch.setattr(main.settings, "rate_chat_per_minute", 2, raising=False)
    monkeypatch.setattr(main, "answer_followup", lambda *a, **k: "ok")
    c = client()
    jid = c.post("/research", data=FORM).json()["job_id"]
    jobs.get_job(jid).status = "done"
    msg = {"message": "question"}
    assert c.post(f"/research/{jid}/chat", json=msg).status_code == 200
    assert c.post(f"/research/{jid}/chat", json=msg).status_code == 200
    assert c.post(f"/research/{jid}/chat", json=msg).status_code == 429


def test_old_jobs_are_evicted(monkeypatch):
    monkeypatch.setattr(main.settings, "max_stored_jobs", 3, raising=False)
    for _ in range(5):
        jobs.create_job("topic topic", [], "anonymous").status = "done"
    assert len(jobs._jobs) <= 3


def test_upload_size_limits(monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_mb", 1, raising=False)
    c = client()
    # one file over the per-file limit -> rejected while reading
    big = [("files", ("big.txt", b"a" * (3 * 1024 * 1024), "text/plain"))]
    r = c.post("/research", data=FORM, files=big)
    assert r.status_code == 413 and "larger than 1 MB" in r.json()["detail"]
    # whole request over the total limit -> rejected before parsing (Content-Length)
    huge = [("files", ("huge.txt", b"a" * (7 * 1024 * 1024), "text/plain"))]
    assert c.post("/research", data=FORM, files=huge).status_code == 413
    # a small file is fine
    small = [("files", ("ok.txt", b"some useful notes about solar panels", "text/plain"))]
    assert c.post("/research", data=FORM, files=small).status_code == 202


def test_chunked_upload_without_content_length_is_cut_off(monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_mb", 1, raising=False)

    def body():
        yield b'--X\r\nContent-Disposition: form-data; name="query"\r\n\r\nSolar energy topic\r\n'
        yield b'--X\r\nContent-Disposition: form-data; name="files"; filename="a.txt"\r\n\r\n'
        for _ in range(8):
            yield b"a" * (1024 * 1024)
        yield b"\r\n--X--\r\n"

    r = client().post("/research", content=body(), headers={"Content-Type": "multipart/form-data; boundary=X"})
    assert r.status_code == 413
