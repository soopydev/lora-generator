"""Single background thread: ComfyUI jobs run strictly one at a time. Pending jobs can be cancelled, and the running
one stopped (hooks wired by `chargen serve`: Pipeline.cancelled / stop_job / resume_jobs)."""
from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger("chargen.worker")


@dataclass(eq=False)
class Job:
    id: int
    label: str
    fn: Callable
    args: tuple
    project: str | None = None  # args[0]: every job function takes the project name first
    late: bool = False
    offline: bool = False  # needs no ComfyUI: runs while it is down, before the jobs that wait for it
    cancelled: bool = field(default=False)


def _noop(*_):
    pass


class Worker:
    def __init__(self, ready: Callable[[], bool] = lambda: True, retry_delay: float = 5.0,
                 cleanup: Callable[[Job], None] = _noop, stop: Callable[[Job], None] = _noop,
                 resume: Callable[[], None] = _noop):
        """cleanup(job) records a job cancelled before it ran; stop(job) stops the running job (its own error
        handling then records the cancel); resume() runs before each job (undoes stop)."""
        self._jobs: deque[Job] = deque()
        self._cv = threading.Condition()
        # held while stopping the running job and while a job starts: a stop decided for a job that has finished
        # meanwhile must not land on the next one (it would undo nothing: resume() already ran for it)
        self._stop_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._ready = ready
        self._delay = retry_delay
        self._cleanup, self._stop, self._resume = cleanup, stop, resume
        self._thread: threading.Thread | None = None
        self._unfinished = 0
        self.current: str | None = None  # the status bar's text, incl. "waiting for ComfyUI (...)"
        self.current_job: Job | None = None
        self.last_error: str | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="chargen-worker")
            self._thread.start()

    def submit(self, label: str, fn: Callable, *args, offline: bool = False) -> Job:
        return self._submit(label, fn, args, first=False, offline=offline)

    def submit_next(self, label: str, fn: Callable, *args, offline: bool = False) -> Job:
        """Run it right after the current job, before everything that waits: short work the user waits for, that no
        other job depends on."""
        return self._submit(label, fn, args, first=True, offline=offline)

    def submit_late(self, label: str, fn: Callable, *args, offline: bool = False) -> Job:
        """Run it when no other job waits: work that can wait, where every turn costs a model's load."""
        return self._submit(label, fn, args, first=False, late=True, offline=offline)

    def _submit(self, label: str, fn: Callable, args: tuple, first: bool, late: bool = False,
                offline: bool = False) -> Job:
        project = args[0] if args and isinstance(args[0], str) else None
        job = Job(id=next(self._ids), label=label, fn=fn, args=args, project=project, late=late, offline=offline)
        with self._cv:
            waiting = len(self._jobs) if late else sum(not j.late for j in self._jobs)  # the late ones are last
            self._jobs.insert(0 if first else waiting, job)
            self._unfinished += 1
            self._cv.notify_all()
        return job

    def pending(self) -> int:
        with self._cv:
            return len(self._jobs)

    def jobs(self) -> list[Job]:
        """The pending jobs, in the order they will run."""
        with self._cv:
            return list(self._jobs)

    def join(self) -> None:
        with self._cv:
            self._cv.wait_for(lambda: self._unfinished == 0)

    # ---------- cancelling ----------
    def cancel(self, job_id: int) -> bool:
        return self._cancel(lambda j: j.id == job_id) > 0

    def cancel_project(self, name: str) -> int:
        key = name.casefold()  # project names are case-insensitive on Windows
        return self._cancel(lambda j: j.project is not None and j.project.casefold() == key)

    def cancel_all(self) -> int:
        return self._cancel(lambda j: True)

    def _cancel(self, match: Callable[[Job], bool]) -> int:
        """Drop the matching pending jobs (their cleanup runs here, outside the lock) and stop the running job if it
        matches. Returns how many jobs were cancelled."""
        with self._cv:
            dropped = [j for j in self._jobs if match(j)]
            for j in dropped:
                self._jobs.remove(j)
                j.cancelled = True
            self._unfinished -= len(dropped)
            cur = self.current_job
            stop = cur is not None and not cur.cancelled and match(cur)
            if stop:
                cur.cancelled = True
            waiting = stop and not self._started
            self._cv.notify_all()
        for j in dropped:
            self._safe(self._cleanup, j)
        if stop and not waiting:  # a job still waiting for ComfyUI is cleaned up by the worker instead of running
            with self._stop_lock:
                if self.current_job is cur:  # not finished meanwhile
                    self._safe(self._stop, cur)
        return len(dropped) + int(stop)

    @staticmethod
    def _safe(fn: Callable, *args) -> None:
        try:
            fn(*args)
        except Exception:
            log.exception("cancel hook %s failed", getattr(fn, "__name__", fn))

    # ---------- the loop ----------
    _started = False  # the current job's function has been called (it is past waiting for ComfyUI)

    def running_job(self) -> Job | None:
        """The job whose function is running now (None while the current one still waits for ComfyUI: a cancelled
        waiting job never runs)."""
        with self._cv:
            return self.current_job if self._started else None

    def _next_offline(self) -> Job | None:
        return next((j for j in self._jobs if j.offline), None)

    def _loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._jobs))
                job = self._jobs.popleft()
                self.current_job, self._started = job, False
            try:
                while not job.cancelled and not job.offline and not self._ready():
                    self.current = f"waiting for ComfyUI ({job.label})"
                    with self._cv:  # a cancel wakes it at once, and so does a job that can run now
                        self._cv.wait_for(lambda: job.cancelled or self._next_offline(), timeout=self._delay)
                        if not job.cancelled and (other := self._next_offline()):
                            self._jobs.remove(other)
                            self._jobs.insert(sum(not j.late for j in self._jobs) if job.late else 0, job)
                            job = self.current_job = other
                with self._stop_lock, self._cv:  # a cancel either sees it started (stop) or not (cleanup)
                    self._safe(self._resume)  # undoes a stop of an earlier job; stops of this one come after
                    self._started = not job.cancelled
                if not self._started:
                    self._safe(self._cleanup, job)
                    continue
                self.current = job.label
                job.fn(*job.args)
            except Exception as e:  # a failed job must never kill the worker
                if job.cancelled:
                    log.info("job %s stopped: %s", job.label, e)
                else:
                    self.last_error = f"{job.label}: {e}"
                    log.exception("job %s failed", job.label)
            finally:
                with self._cv:
                    self.current = None
                    self.current_job = None
                    self._started = False
                    self._unfinished -= 1
                    self._cv.notify_all()
