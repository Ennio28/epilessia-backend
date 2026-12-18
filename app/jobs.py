"""Gestione dei job di training in background (uno alla volta)."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


class JobCancelled(Exception):
    pass


class Job:
    def __init__(self, label: str):
        self.id = uuid.uuid4().hex[:12]
        self.label = label
        self.state = "queued"  # queued | running | done | error | cancelled
        self.progress = 0.0
        self.stage = ""
        self.stage_index = 0
        self.n_stages = 1
        self.history: list[dict] = []
        self.result: Any = None
        self.error: str | None = None
        self.started: float | None = None   # time.time() all'avvio, per tempo trascorso e stima
        self.finished: float | None = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    # -- usati dal codice di training ------------------------------------- #
    def check(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled()

    def start_stage(self, name: str, index: int, total: int) -> None:
        with self._lock:
            self.stage, self.stage_index, self.n_stages = name, index, total

    def report(self, epoch: int, epochs: int, train_loss: float, val_loss: float | None) -> None:
        with self._lock:
            self.progress = (self.stage_index + epoch / epochs) / self.n_stages
            self.history.append({
                "stage": self.stage, "epoch": epoch,
                "train_loss": train_loss, "val_loss": val_loss,
            })

    # -- usati dall'API ----------------------------------------------------- #
    def cancel(self) -> None:
        self._cancel.set()

    def snapshot(self) -> dict:
        with self._lock:
            elapsed = None
            if self.started is not None:
                elapsed = (self.finished or time.time()) - self.started
            # stima del tempo che manca: proporzionale all'avanzamento (dopo almeno il 2%)
            remaining = None
            if self.state == "running" and elapsed is not None and self.progress >= 0.02:
                remaining = elapsed * (1 - self.progress) / self.progress
            return {
                "id": self.id, "label": self.label, "state": self.state,
                "progress": round(self.progress, 4), "stage": self.stage,
                "elapsed_s": None if elapsed is None else round(elapsed, 1),
                "remaining_s": None if remaining is None else round(remaining, 1),
                "history": list(self.history), "result": self.result, "error": self.error,
            }


class JobManager:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="train")
        self._jobs: dict[str, Job] = {}

    def submit(self, label: str, fn: Callable[[Job], Any]) -> Job:
        job = Job(label)
        self._jobs[job.id] = job

        def run() -> None:
            if job._cancel.is_set():
                job.state = "cancelled"
                return
            job.started = time.time()
            job.state = "running"
            try:
                job.result = fn(job)
                job.progress = 1.0
                job.state = "done"
            except JobCancelled:
                job.state = "cancelled"
            except Exception as e:  # noqa: BLE001 - l'errore viene mostrato all'utente
                traceback.print_exc()
                job.error = str(e) or e.__class__.__name__
                job.state = "error"
            finally:
                job.finished = time.time()

        self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def is_active(self, label: str) -> bool:
        """C'e' un job in coda o in corso con questa etichetta?"""
        return any(j.label == label and j.state in ("queued", "running") for j in list(self._jobs.values()))


manager = JobManager()
