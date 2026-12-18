"""The queue page: running job, pending jobs by project, cancel / stop."""
import pytest
from fastapi.testclient import TestClient

from chargen.web.app import create_app
from chargen.worker import Job, Worker


@pytest.fixture
def queue(store, pipeline, fake_comfy):
    """A worker that never starts: submitted jobs stay pending. stop() records what was stopped."""
    stopped = []
    w = Worker(cleanup=pipeline.cancelled, stop=stopped.append)
    w.stopped = stopped
    return w, TestClient(create_app(store, pipeline, w, fake_comfy, problems=[]))


def _running(w, label="hero: train", project="hero"):
    w.current_job, w._started, w.current = Job(id=99, label=label, fn=print, args=(project,), project=project), True, label


def test_empty_queue(queue):
    w, client = queue
    page = client.get("/queue").text
    assert "Nothing is running" in page and 'hx-get="/queue/list"' in page


def test_lists_running_and_pending_by_project(queue):
    w, client = queue
    _running(w)
    w.submit("hero: shot s1", print, "hero", "s1", "c1")
    w.submit("other: analyze", print, "other")
    w.submit("hero: shot s2", print, "hero", "s2", "c2")
    page = client.get("/queue/list").text
    assert "hero: train" in page and 'action="/queue/cancel/99"' in page and ">Stop<" in page
    assert page.index("hero: shot s1") < page.index("hero: shot s2") < page.index("other: analyze")  # grouped
    assert 'action="/queue/cancel-project/hero"' in page and 'action="/queue/cancel-all"' in page
    assert ">3<" in page and ">shot s1<" in page


def test_cancel_one_job_records_it(queue, store, pipeline, project):
    w, client = queue
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    job = w.submit(f"{project}: panel front", pipeline.render_panel, project, "front", cid)
    r = client.post(f"/queue/cancel/{job.id}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/queue"
    assert w.jobs() == [] and store.load(project).panel("front").candidate(cid).error == "cancelled"
    assert client.post("/queue/cancel/12345", follow_redirects=False).status_code == 303  # already gone: no error


def test_stop_running_and_cancel_project_and_all(queue):
    w, client = queue
    _running(w)
    w.submit("hero: a", print, "hero")
    w.submit("other: b", print, "other")
    client.post("/queue/cancel-project/hero")
    assert [j.label for j in w.jobs()] == ["other: b"] and [j.id for j in w.stopped] == [99]
    client.post("/queue/cancel-all")
    assert w.jobs() == []


def test_status_pills_link_to_the_queue(queue):
    w, client = queue
    _running(w)
    w.submit("hero: a", print, "hero")
    status = client.get("/status").text
    assert status.count('href="/queue"') == 2
