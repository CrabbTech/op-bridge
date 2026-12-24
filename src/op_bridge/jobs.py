"""Background jobs: device operations longer than a chat client's tool-call timeout.

Chat clients cut a tool call off after about a minute, so a take, a tape capture or a long vocoder
line cannot run inside one call. A job runs the same code on a daemon thread while the tool returns
at once with a job id; job_status reports progress and, when done, the very result a direct call
would have returned. A job can be cancelled between events; the player checks the flag and the
device context releases the notes it holds. Work that a call waits for has such a flag too: it is set when
the client cancels the call or goes away."""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import anyio.from_thread


class Cancelled(Exception):
    """Raised inside a job's work when cancel_job was called, with what that leaves behind, if anything."""


class _CallCancelled(threading.Event):
    """The cancel flag of work a tool call waits for. The SDK leaves the thread it is on alone when the client cancels the call or
    closes the connection, so the thread has to ask; for any other thread the answer would be about another call."""
    def __init__(self):
        super().__init__()
        self._thread = threading.get_ident()

    def is_set(self) -> bool:
        if not super().is_set() and threading.get_ident() == self._thread:
            try:
                anyio.from_thread.check_cancelled()
            except asyncio.CancelledError:
                self.set()
            except RuntimeError:        # this thread is on no call, but on a script or a test
                pass
        return super().is_set()


@dataclass(eq=False)
class Job:
    id: str
    kind: str
    name: str
    expected_seconds: float
    started: float = field(default_factory=time.time)
    stage: str = "starting"
    done: bool = False
    ok: bool | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    finished: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)       # asked to stop
    stopped: bool = False                                                  # did stop because of it
    background: bool = True                                                # False: a tool call waits for it

    @property
    def status(self) -> str:
        if not self.done:
            return "cancelling" if self.cancel.is_set() else "running"
        if self.ok:
            return "done"
        return "cancelled" if self.stopped else "failed"

    def snapshot(self) -> dict[str, Any]:
        elapsed = (self.finished or time.time()) - self.started
        progress = 1.0 if self.done else (min(0.98, elapsed / self.expected_seconds) if self.expected_seconds > 0 else 0.0)
        d: dict[str, Any] = {"job_id": self.id or None, "kind": self.kind, "name": self.name, "status": self.status, "stage": self.stage,
                             "elapsed_seconds": round(elapsed, 1), "expected_seconds": round(self.expected_seconds, 1), "progress": round(progress, 2),
                             "remaining_seconds": 0.0 if self.done else round(max(0.0, self.expected_seconds - elapsed), 1)}
        if self.done:
            d["result"] = self.result
            d["error"] = self.error
        return d


class Jobs:
    """Registry of jobs; keeps the last `keep` finished ones."""

    def __init__(self, keep: int = 50):
        self._jobs: dict[str, Job] = {}
        self._calls: set[Job] = set()
        self._lock = threading.Lock()
        self._keep = keep
        self.over = False               # the server is about to end: nothing new begins

    def run(self, kind: str, name: str, expected_seconds: float, work: Callable[[Job], dict[str, Any]]) -> dict[str, Any]:
        """Do the work at once, while the tool call waits for it."""
        job = Job("", kind, name, float(expected_seconds), cancel=_CallCancelled(), background=False)
        with self._lock:
            self._calls.add(job)
        try:
            return work(job)
        except Cancelled as e:
            raise Cancelled(str(e) or "it was stopped before it was done") from e
        finally:
            with self._lock:
                self._calls.discard(job)

    def start(self, job_id: str, kind: str, name: str, expected_seconds: float, work: Callable[[Job], dict[str, Any]]) -> Job:
        job = Job(job_id, kind, name, float(expected_seconds))

        def run() -> None:
            try:
                job.result = work(job)
                job.ok = True
            except Cancelled as e:
                job.ok, job.stopped = False, True
                job.error = str(e) or "cancelled"
            except Exception as e:  # reported through job_status, never lost
                job.ok = False
                job.error = f"{type(e).__name__}: {e}"
            finally:
                job.done = True
                job.finished = time.time()
                job.stage = "finished"

        with self._lock:
            self._jobs[job_id] = job
            finished = [j for j in self._jobs.values() if j.done]
            for old in sorted(finished, key=lambda j: j.finished or 0)[: max(0, len(finished) - self._keep)]:
                self._jobs.pop(old.id, None)
        threading.Thread(target=run, name=f"op-bridge-job-{job_id}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.started)

    def running(self) -> list[Job]:
        """The background jobs that are not done, and then the work that calls wait for."""
        with self._lock:
            return [*sorted((j for j in self._jobs.values() if not j.done), key=lambda j: j.started), *self._calls]

    def stop(self, over: bool = False) -> list[Job]:
        """Ask everything that runs to stop, as cancel() does one job, and return what that was. `over`: for good, because the server ends."""
        self.over = self.over or over
        running = self.running()
        for job in running:
            job.cancel.set()
        return running

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job is None:
            raise KeyError(f"no job {job_id!r}")
        job.cancel.set()
        return job


def check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()
