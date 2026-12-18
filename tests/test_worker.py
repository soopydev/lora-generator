from chargen.worker import Worker


def test_runs_jobs_in_order_and_records_errors():
    done = []
    w = Worker(retry_delay=0)
    w.start()
    w.submit("a", done.append, 1)
    w.submit("boom", lambda: 1 / 0)
    w.submit("b", done.append, 2)
    w.join()
    assert done == [1, 2]
    assert w.last_error.startswith("boom: division by zero")
    assert w.current is None and w.pending() == 0


def test_waits_until_ready():
    state = {"calls": 0}

    def ready():
        state["calls"] += 1
        return state["calls"] > 2

    done = []
    w = Worker(ready=ready, retry_delay=0)
    w.start()
    w.submit("a", done.append, 1)
    w.join()
    assert done == [1] and state["calls"] == 3


import threading
import time

from chargen.worker import Job


def _blocked_worker(**kw):
    """A worker whose first job blocks until release.set(): later jobs stay pending."""
    release, started = threading.Event(), threading.Event()

    def block(name):
        started.set()
        release.wait(5)
    w = Worker(retry_delay=0, **kw)
    w.start()
    w.submit("p: block", block, "p")
    assert started.wait(5)
    return w, release


def test_jobs_lists_pending_with_project_and_ids():
    w, release = _blocked_worker()
    w.submit("a: shot 1", lambda name, sid: None, "a", "s1")
    w.submit("b: shot 2", lambda name: None, "b")
    jobs = w.jobs()
    assert [(j.label, j.project) for j in jobs] == [("a: shot 1", "a"), ("b: shot 2", "b")]
    assert len({j.id for j in jobs}) == 2 and w.pending() == 2
    assert w.current_job.project == "p" and w.current == "p: block"
    release.set()
    w.join()
    assert w.current_job is None and w.jobs() == []


def test_cancel_pending_runs_cleanup_not_the_job():
    cleaned, ran = [], []
    w, release = _blocked_worker(cleanup=cleaned.append)
    w.submit("a: x", ran.append, "a")
    job = w.jobs()[0]
    assert w.cancel(job.id) is True
    assert cleaned == [job] and w.jobs() == [] and w.pending() == 0
    assert w.cancel(job.id) is False  # gone
    release.set()
    w.join()
    assert ran == []


def test_cancel_current_stops_it_and_hides_its_error():
    stopped, resumed = [], []
    release, started = threading.Event(), threading.Event()

    def job(name):
        started.set()
        release.wait(5)
        raise RuntimeError("cancelled")
    w = Worker(retry_delay=0, stop=stopped.append, resume=lambda: resumed.append(1))
    w.start()
    w.submit("p: job", job, "p")
    assert started.wait(5)
    cur = w.current_job
    assert w.cancel(cur.id) is True and stopped == [cur] and cur.cancelled
    release.set()
    w.join()
    assert w.last_error is None and resumed  # resumed before the job started


def test_cancel_while_waiting_for_comfy_runs_cleanup():
    cleaned, ran = [], []
    online = threading.Event()
    w = Worker(ready=online.is_set, retry_delay=0.01, cleanup=cleaned.append)
    w.start()
    w.submit("a: x", ran.append, "a")
    deadline = time.monotonic() + 5
    while not (w.current or "").startswith("waiting"):
        assert time.monotonic() < deadline
        time.sleep(0.001)
    job = w.current_job
    assert w.cancel(job.id)
    w.join()
    assert ran == [] and cleaned == [job]


def test_cancel_project_and_all():
    cleaned, stopped = [], []
    w, release = _blocked_worker(cleanup=cleaned.append, stop=stopped.append)
    for label, proj in [("a1", "a"), ("b1", "b"), ("a2", "a")]:
        w.submit(label, lambda name: None, proj)
    assert w.cancel_project("a") == 2
    assert [j.label for j in w.jobs()] == ["b1"] and [j.label for j in cleaned] == ["a1", "a2"]
    assert w.cancel_project("p") == 1 and stopped and stopped[0].project == "p"
    assert w.cancel_all() == 1 and w.jobs() == []
    release.set()
    w.join()


def test_project_is_none_without_a_name_argument():
    w = Worker()
    w.submit("x", lambda: None)
    assert w.jobs()[0].project is None and isinstance(w.jobs()[0], Job)



def test_a_stop_for_a_finished_job_does_not_hit_the_next_one():
    """cancel() decides to stop the running job outside the stop lock; if the job finishes before cancel() gets the
    lock, the stop must not be applied (it would hit the next job)."""
    stopped = []
    w = Worker(stop=stopped.append)  # not started: the test plays the worker loop
    stale = Job(id=1, label="p: a", fn=print, args=("p",), project="p")
    w.current_job, w._started = stale, True
    lock = w._stop_lock

    class FinishesWhileWaiting:  # the job ends just as cancel() acquires the stop lock
        def __enter__(self):
            lock.acquire()
            w.current_job = None

        def __exit__(self, *exc):
            lock.release()
    w._stop_lock = FinishesWhileWaiting()
    assert w.cancel(stale.id) and stopped == []


def test_a_cancel_wakes_a_job_waiting_for_comfy_at_once():
    cleaned = []
    w = Worker(ready=lambda: False, retry_delay=30, cleanup=cleaned.append)
    w.start()
    job = w.submit("a: x", print, "a")
    deadline = time.monotonic() + 5
    while w.current_job is None:
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert w.running_job() is None  # waiting, not running
    start = time.monotonic()
    w.cancel(job.id)
    w.join()
    assert cleaned == [job] and time.monotonic() - start < 2


def test_late_jobs_run_when_nothing_else_waits():
    w = Worker()  # not started: everything waits
    late = w.submit_late("a: late 1", print, "a")
    w.submit("a: job 1", print, "a")
    w.submit_late("b: late 2", print, "b")
    w.submit("b: job 2", print, "b")
    w.submit_next("b: now", print, "b")
    assert [j.label for j in w.jobs()] == ["b: now", "a: job 1", "b: job 2", "a: late 1", "b: late 2"]
    assert w.cancel(late.id) and [j.label for j in w.jobs()][-2:] == ["b: job 2", "b: late 2"]


def test_an_offline_job_does_not_wait_for_comfyui():
    up = threading.Event()
    done = []
    w = Worker(ready=up.is_set, retry_delay=0.01)
    w.start()
    w.submit("chat", done.append, "chat", offline=True)
    w.submit_late("sort", done.append, "sort", offline=True)
    w.join()
    assert done == ["chat", "sort"]
    w.submit("render", done.append, "render")
    w.submit_next("chat", done.append, "again", offline=True)
    time.sleep(0.1)
    assert "render" not in done  # still waits
    up.set()
    w.join()
    assert sorted(done) == ["again", "chat", "render", "sort"]


def test_an_offline_job_overtakes_one_that_waits_for_comfyui():
    up = threading.Event()
    done = []
    w = Worker(ready=up.is_set, retry_delay=5)
    w.start()
    w.submit("p: render", done.append, "render")
    while w.current is None:
        time.sleep(0.01)
    w.submit_next("d: chat", done.append, "chat", offline=True)
    until = time.monotonic() + 3
    while not done and time.monotonic() < until:
        time.sleep(0.01)
    assert done == ["chat"]
    up.set()
    w.join()
    assert done == ["chat", "render"]


def test_a_waiting_job_that_was_overtaken_can_be_cancelled():
    cleaned, done = [], []
    w = Worker(ready=lambda: False, retry_delay=5, cleanup=lambda j: cleaned.append(j.label))
    w.start()
    w.submit("p: render", done.append, "p")
    while w.current is None:
        time.sleep(0.01)
    w.submit_next("d: chat", done.append, "chat", offline=True)
    until = time.monotonic() + 3
    while not done and time.monotonic() < until:
        time.sleep(0.01)
    assert w.cancel_project("p") == 1
    w.join()
    assert done == ["chat"] and cleaned == ["p: render"]


def test_an_overtaken_late_job_stays_behind_the_others():
    up = threading.Event()
    done = []
    w = Worker(ready=up.is_set, retry_delay=0.02)
    w.start()
    w.submit_late("p: second opinion", done.append, "late")
    while w.current is None:
        time.sleep(0.01)
    w.submit("p: portraits", done.append, "portraits")
    w.submit_next("d: chat", done.append, "chat", offline=True)
    while not done:
        time.sleep(0.01)
    w.submit("p: shot", done.append, "shot")
    up.set()
    w.join()
    assert done == ["chat", "portraits", "shot", "late"]


def test_an_overtaken_job_keeps_its_turn():
    up = threading.Event()
    done = []
    w = Worker(ready=up.is_set, retry_delay=0.02)
    w.start()
    w.submit("a", done.append, "first")
    while w.current is None:
        time.sleep(0.01)
    w.submit("b", done.append, "second")
    w.submit_next("chat", done.append, "chat", offline=True)
    while not done:
        time.sleep(0.01)
    up.set()
    w.join()
    assert done == ["chat", "first", "second"]
