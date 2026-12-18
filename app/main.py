"""API FastAPI: dataset, training in background, test di reti salvate."""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from . import data, db, pg_api, pgdb, pipeline
from .config import DATA_DIR, FRONTEND_DIST, MAX_UPLOAD_BYTES
from .jobs import manager
from .models import KINDS

Kind = Literal["multilayer", "delays", "cnn", "lstm", "autoencoder"]

Specification = Literal["prediction", "detection", "none"]

log = logging.getLogger("epilessia")

app = FastAPI(title="Epilepsy detection & prediction")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
)


class TrainRequest(BaseModel):
    dataset: str
    network: Kind
    balance: bool = False
    specification: Specification = "prediction"
    classification: Literal["point", "group"] = "point"
    epochs: int = Field(50, ge=1, le=1000)
    enc1: Literal[25, 20, 15] = 25
    enc2: Literal[25, 20, 15, 10] = 25
    context: bool = True     # feature di contesto temporale (non usate dalla CNN)
    calibrate: bool = True   # calibrazione della soglia sulla validazione
    split: Literal["seizures", "time"] = "seizures"  # time = come l'originale MATLAB
    seq_len: int = Field(1, ge=1, le=120)  # solo LSTM: secondi di storia per predizione


class TestRequest(BaseModel):
    dataset: str
    network: Kind
    balance: bool = False
    classification: Literal["point", "group"] = "point"


def _check_dataset(dataset_id: str) -> None:
    if not data.valid_id(dataset_id):
        raise HTTPException(400, "Identificativo dataset non valido")
    if not data.dataset_exists(dataset_id):
        raise HTTPException(404, f"Dataset '{dataset_id}' non trovato")


app.include_router(pg_api.router)


@app.exception_handler(pgdb.PgUnavailable)
def pg_unavailable(_request, exc: pgdb.PgUnavailable):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.get("/api/datasets")
def get_datasets():
    out = []
    for d in data.list_datasets():
        try:
            out.append({**d, **data.dataset_info(d["id"])})
        except Exception as e:  # file corrotto: lo segnaliamo senza rompere la lista
            out.append({**d, "error": str(e)})
    return out


@app.post("/api/datasets")
async def upload_dataset(file: UploadFile = File(...)):
    stem = Path(file.filename or "").stem
    if not (file.filename or "").lower().endswith(".mat") or not data.valid_id(stem) \
            or stem in (data.SYNTHETIC_ID, data.COMBINED_ID):
        raise HTTPException(400, "Serve un file .mat con nome alfanumerico (es. 54802.mat)")

    with tempfile.NamedTemporaryFile(dir=DATA_DIR, suffix=".part", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        size = 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                tmp_path.unlink(missing_ok=True)
                raise HTTPException(413, "File troppo grande")
            tmp.write(chunk)
    try:
        await run_in_threadpool(data.read_mat, tmp_path)  # validazione, senza bloccare il server
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(422, str(e)) from e
    tmp_path.replace(data.dataset_path(stem))
    return {"id": stem, **(await run_in_threadpool(data.dataset_info, stem))}


@app.get("/api/models")
def get_models(dataset: str):
    _check_dataset(dataset)
    return pipeline.saved_models(dataset)


def _run_summary(run: dict | None) -> dict | None:
    """Esecuzione dello storico ridotta a quello che serve per descrivere una rete (niente timeline/loss)."""
    if run is None:
        return None
    res = run["result"]
    return {
        "id": run["id"], "created_at": run["created_at"], "duration_s": run["duration_s"],
        "classification": run["classification"],
        "preictal": res["preictal"], "ictal": res["ictal"], "events": res.get("events"),
        "n_test": res.get("n_test"), "support": res.get("support"),
    }


@app.get("/api/saved")
def get_saved(dataset: str | None = None):
    """Tutte le reti salvate (o quelle di un dataset) con architettura, impostazioni e ultimi risultati."""
    if dataset is not None:
        _check_dataset(dataset)
    out = []
    for ds in [dataset] if dataset else pipeline.saved_datasets():
        for kind in KINDS:
            info = pipeline.describe_model(ds, kind)
            if info is None:
                continue
            try:
                train_run, test_run = db.latest_run(ds, kind, "train"), db.latest_run(ds, kind, "test")
            except Exception:  # noqa: BLE001 - lo storico e' un di piu': la rete resta visibile
                log.exception("Storico non disponibile")
                train_run = test_run = None
            # il training registrato deve essere quello della rete salvata (non uno precedente)
            if train_run and train_run["created_at"] < info["meta"].get("trained_at", ""):
                train_run = None
            out.append({**info, "train_run": _run_summary(train_run), "test_run": _run_summary(test_run)})
    return out


@app.delete("/api/models/{dataset}/{network}")
def delete_saved_model(dataset: str, network: Kind):
    if not data.valid_id(dataset):
        raise HTTPException(400, "Identificativo dataset non valido")
    if not pipeline.delete_model(dataset, network):
        raise HTTPException(404, f"Nessuna rete '{network}' salvata per il dataset '{dataset}'")
    return {"deleted": f"{dataset}/{network}"}


@app.post("/api/train")
def start_training(req: TrainRequest):
    _check_dataset(req.dataset)
    if req.network == "autoencoder" and req.enc2 > req.enc1:
        raise HTTPException(
            422, "Number of features in the first encoder cannot be lower than in the second encoder")
    opts = pipeline.TrainOptions(
        dataset=req.dataset, kind=req.network, balance=req.balance,
        specification=req.specification, group=req.classification == "group",
        epochs=req.epochs, enc1=req.enc1, enc2=req.enc2,
        context=req.context, calibrate=req.calibrate, split=req.split, seq_len=req.seq_len,
    )
    def work(job):
        started = time.perf_counter()
        result = pipeline.train(job, opts)
        result["run_id"] = _record(
            "train", req, result, duration_s=time.perf_counter() - started,
            history=job.snapshot()["history"])
        return result

    job = manager.submit(f"{req.network} @ {req.dataset}", work)
    return job.snapshot()


@app.post("/api/test")
def test_network(req: TestRequest):
    _check_dataset(req.dataset)
    try:
        result = pipeline.test_saved(req.dataset, req.network, req.balance,
                                     req.classification == "group")
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    result["run_id"] = _record("test", req, result)
    return result


def _record(action: str, req: TrainRequest | TestRequest, result: dict, **extra) -> int | None:
    """Salva l'esecuzione nello storico. Un errore del db non deve far perdere il risultato."""
    train = isinstance(req, TrainRequest)
    try:
        # le reti sono salvate per (dataset, rete): un test usa sempre l'ultima, col bilanciamento
        # con cui e' stata addestrata, che e' quello da registrare (non il flag della richiesta)
        return db.save_run(
            action=action, dataset=req.dataset, network=req.network,
            balance=req.balance if train else bool(result["meta"].get("balance", req.balance)),
            specification=req.specification if train else result["meta"]["specification"],
            classification=req.classification, result=result,
            epochs=req.epochs if train else result["meta"].get("epochs"),
            enc1=req.enc1 if train else result["meta"].get("enc1"),
            enc2=req.enc2 if train else result["meta"].get("enc2"), **extra)
    except Exception:  # noqa: BLE001
        log.exception("Impossibile salvare l'esecuzione nel database")
        return None


@app.get("/api/runs")
def get_runs(dataset: str | None = None, limit: int = 50):
    return db.list_runs(dataset, limit)


@app.get("/api/runs/{run_id}")
def get_run(run_id: int):
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(404, "Esecuzione non trovata")
    return run


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: int):
    if not db.delete_run(run_id):
        raise HTTPException(404, "Esecuzione non trovata")
    return {"deleted": run_id}


@app.delete("/api/runs")
def clear_runs(dataset: str | None = None):
    return {"deleted": db.clear_runs(dataset)}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Job non trovato")
    return job.snapshot()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Job non trovato")
    job.cancel()
    return job.snapshot()


@app.get("/api/health")
def health():
    return {"ok": True, "networks": list(KINDS)}


# Se il frontend e' stato compilato (npm run build) viene servito dallo stesso processo.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
