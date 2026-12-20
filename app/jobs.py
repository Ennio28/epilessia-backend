"""Gestione dei job di training in background (uno alla volta)."""
from __future__ import annotations

import itertools
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


class JobCancelled(Exception):
    pass


_SEQ = itertools.count()  # ordine di invio: time.time() ha risoluzione ~15 ms su Windows e darebbe pari merito
MAX_FINISHED_JOBS = 50  # i job conclusi (con il loro risultato) piu' vecchi vengono dimenticati


class Job:
    def __init__(self, label: str, info: dict | None = None):
        self.id = uuid.uuid4().hex[:12]
        self.label = label
        self.info = info or {}   # es. dataset, rete, epoche richieste: serve a descrivere il job in elenco
        self.queue_position = 0  # 0 = in esecuzione o terminato; 1 = prossimo in coda, ...
        self.submitted = time.time()
        self.seq = next(_SEQ)
        self.state = "queued"  # queued | running | done | error | cancelled
        self.progress = 0.0
        self.stage = ""
        self.stage_index = 0
        self.n_stages = 1
        self.history: list[dict] = []
        self.epoch = 0                      # epoca corrente e totale dello stage in corso
        self.epochs = 0
        self.early_stops: list[dict] = []   # {stage, epoch, best_epoch}: stage fermati prima delle epoche richieste
        self.best: dict[str, dict] = {}     # stage -> {epoch, val_loss}: epoca della rete tenuta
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
            self.epoch, self.epochs = epoch, epochs
            self.progress = (self.stage_index + epoch / epochs) / self.n_stages
            self.history.append({
                "stage": self.stage, "epoch": epoch,
                "train_loss": train_loss, "val_loss": val_loss,
            })

    def stopped_early(self, epoch: int, best_epoch: int) -> None:
        with self._lock:
            self.early_stops.append({"stage": self.stage, "epoch": epoch, "best_epoch": best_epoch})
            self.progress = (self.stage_index + 1) / self.n_stages  # il resto dello stage non serve piu'

    def set_best(self, epoch: int, val_loss: float) -> None:
        with self._lock:
            self.best[self.stage] = {"epoch": epoch, "val_loss": val_loss}

    # -- usati dall'API ----------------------------------------------------- #
    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            if self.state == "queued":  # non e' ancora partito: lo si annulla subito, senza aspettare gli altri
                self.state = "cancelled"
                self.queue_position = 0
                self.finished = time.time()

    def snapshot(self, history: bool = True) -> dict:
        """Stato del job. ``history=False`` omette la curva di loss (che cresce a ogni epoca) per chi
        interroga spesso lo stato e la ha gia'."""
        with self._lock:
            elapsed = None
            if self.started is not None:
                elapsed = (self.finished or time.time()) - self.started
            # stima del tempo che manca: proporzionale all'avanzamento (dopo almeno il 2%)
            remaining = None
            if self.state == "running" and elapsed is not None and self.progress >= 0.02:
                remaining = elapsed * (1 - self.progress) / self.progress
            last = self.history[-1] if self.history else {}
            out = {
                "id": self.id, "label": self.label, "state": self.state, **self.info,
                "progress": round(self.progress, 4), "stage": self.stage,
                "stage_index": self.stage_index, "n_stages": self.n_stages,
                "epoch": self.epoch, "epochs": self.epochs,
                "train_loss": last.get("train_loss"), "val_loss": last.get("val_loss"),
                "queue_position": self.queue_position if self.state == "queued" else 0,
                "elapsed_s": None if elapsed is None else round(elapsed, 1),
                "remaining_s": None if remaining is None else round(remaining, 1),
                "early_stops": list(self.early_stops), "best": dict(self.best),
                "result": self.result, "error": self.error,
            }
            if history:
                out["history"] = list(self.history)
            return out

    def summary(self) -> dict:
        """Snapshot senza curva di loss ne' risultato (per l'elenco dei job)."""
        out = self.snapshot(history=False)
        out["has_result"] = out.pop("result") is not None
        return out


class JobManager:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="train")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, label: str, fn: Callable[[Job], Any], info: dict | None = None) -> Job:
        job = Job(label, info)
        with self._lock:
            self._prune()
            self._jobs[job.id] = job
            self._renumber()

        def run() -> None:
            with job._lock:
                if job._cancel.is_set():
                    job.state = "cancelled"
                    return
                job.started = time.time()
                job.state = "running"
            with self._lock:
                self._renumber()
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

    def _renumber(self) -> None:
        """Posizione in coda di ogni job in attesa (1 = il prossimo a partire). Chiamare con ``_lock``."""
        waiting = sorted((j for j in self._jobs.values() if j.state == "queued"), key=lambda j: j.seq)
        for i, j in enumerate(waiting, 1):
            j.queue_position = i

    def _prune(self) -> None:
        """Dimentica i job conclusi piu' vecchi: ognuno tiene in memoria curva di loss e risultato completo."""
        done = sorted((j for j in self._jobs.values() if j.state not in ("queued", "running")),
                      key=lambda j: (j.finished or j.submitted, j.seq))
        for j in done[:max(0, len(done) - MAX_FINISHED_JOBS + 1)]:
            del self._jobs[j.id]

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self, active_only: bool = False) -> list[Job]:
        """Job noti, dal piu' recente; ``active_only``: solo in coda o in corso."""
        with self._lock:
            self._renumber()
            jobs = sorted(self._jobs.values(), key=lambda j: j.seq, reverse=True)
        return [j for j in jobs if not active_only or j.state in ("queued", "running")]

    def active(self, label: str) -> Job | None:
        """Il job in coda o in corso con questa etichetta, se c'e'."""
        return next((j for j in list(self._jobs.values())
                     if j.label == label and j.state in ("queued", "running")), None)

    def is_active(self, label: str) -> bool:
        """C'e' un job in coda o in corso con questa etichetta?"""
        return self.active(label) is not None


manager = JobManager()
