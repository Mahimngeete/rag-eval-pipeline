from __future__ import annotations

from app.db.migrate import upgrade_to_head
from app.db.models import Job, JobStatus
from app.db.session import get_sessionmaker, init_engine
from app.services.jobs.runner import JobRunner, mark_interrupted_jobs


def _sf(tmp_path):
    url = f"sqlite:///{(tmp_path / 'j.db').as_posix()}"
    upgrade_to_head(url)
    init_engine(url)
    return get_sessionmaker()


def test_threaded_job_success_and_failure(tmp_path):
    sf = _sf(tmp_path)
    runner = JobRunner(sf, max_workers=2)

    def ok(ctx):
        ctx.progress(3, 3)
        return {"answer": 42}

    def boom(_ctx):
        raise ValueError("nope")

    ok_id = runner.submit("t", {}, ok)
    bad_id = runner.submit("t", {}, boom)
    runner.wait_all(timeout=10)
    runner.shutdown()
    with sf() as s:
        good, bad = s.get(Job, ok_id), s.get(Job, bad_id)
        assert good.status == JobStatus.SUCCEEDED and good.result == {"answer": 42}
        assert (good.progress, good.total) == (3, 3)
        assert bad.status == JobStatus.FAILED and "nope" in bad.error and bad.finished_at


def test_job_can_report_its_own_failure_status(tmp_path):
    sf = _sf(tmp_path)
    runner = JobRunner(sf, inline=True)
    jid = runner.submit("t", {}, lambda _c: {"_status": JobStatus.FAILED, "why": "bad doc"})
    with sf() as s:
        job = s.get(Job, jid)
        assert job.status == JobStatus.FAILED and job.result == {"why": "bad doc"}


def test_interrupted_jobs_marked_on_startup(tmp_path):
    sf = _sf(tmp_path)
    with sf() as s:
        s.add_all([Job(type="t", status=JobStatus.RUNNING), Job(type="t", status="succeeded")])
        s.commit()
    assert mark_interrupted_jobs(sf) == 1
    with sf() as s:
        assert {j.status for j in s.query(Job)} == {JobStatus.INTERRUPTED, "succeeded"}
