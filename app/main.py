"""API FastAPI: dataset, training in background, test di reti salvate."""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from . import data, db, pg_api, pgdb, pipeline, versions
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
    # ottimizzazione: se omessi valgono i default consigliati per la rete (vedi ``GET /api/train/defaults``)
    weight_decay: float | None = Field(None, ge=0, le=1)
    schedule: Literal["none", "cosine"] | None = None
    patience: int | None = Field(None, ge=0, le=200)   # 0 = nessun early stopping
    noise: float | None = Field(None, ge=0, le=2)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)


class TestRequest(BaseModel):
    dataset: str
    network: Kind
    balance: bool = False
    classification: Literal["point", "group"] = "point"
    version: str | None = None  # assente = versione corrente della rete
    # dataset su cui la rete e' stata addestrata, se diverso da `dataset` (che e' quello su cui si prova)
    model_dataset: str | None = None


class VersionPatch(BaseModel):
    """Solo i campi presenti vengono aggiornati; stringa vuota o null cancellano."""
    model_config = ConfigDict(extra="forbid")
    label: str | None = Field(None, max_length=80)
    notes: str | None = Field(None, max_length=2000)


def _check_dataset(dataset_id: str) -> None:
    if not data.valid_id(dataset_id):
        raise HTTPException(400, "Identificativo dataset non valido")
    if not data.dataset_exists(dataset_id):
        raise HTTPException(404, f"Dataset '{dataset_id}' non trovato")


def _check_version(version: str) -> None:
    if not versions.valid_version(version):
        raise HTTPException(400, "Identificativo versione non valido")


versions.cleanup_tmp()  # temporanei di un salvataggio interrotto (qui e non in on_event: vale anche per TestClient)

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


def _network_entries(ds: str, kind: str, only: str | None = None, current_only: bool = False) -> list[dict]:
    """Versioni salvate di una rete (corrente prima, poi dalla piu' recente) con gli ultimi risultati di ognuna.

    Il run di training/test di una versione e' quello che lo storico le attribuisce (vedi
    ``versions.attribute_runs``). Un file illeggibile e' registrato nel log e saltato; una versione senza
    risultati (valutazione o storico falliti) ha ``train_run`` e ``test_run`` null."""
    infos = []
    for ref in versions.list_versions(ds, kind):
        try:
            infos.append(pipeline.describe_model(ds, kind, ref.version))
        except Exception:  # noqa: BLE001
            log.exception("Rete non leggibile: %s/%s/%s", ds, kind, ref.version)
    infos = [i for i in infos if i is not None]
    try:
        attributed = versions.attribute_runs(
            db.runs_for(ds, kind), [(i["version"], i["meta"].get("trained_at")) for i in infos])
    except Exception:  # noqa: BLE001 - lo storico e' un di piu': la rete resta visibile
        log.exception("Storico non disponibile")
        attributed = {}
    out = []
    for info in infos:
        if (current_only and not info["current"]) or (only is not None and info["version"] != only):
            continue
        runs = attributed.get(info["version"], {})
        full = {}
        for action in ("train", "test"):
            run = runs.get(action)
            try:
                full[action] = db.get_run(run["id"]) if run else None
            except Exception:  # noqa: BLE001
                log.exception("Storico non disponibile")
                full[action] = None
        out.append({**info, "train_run": _run_summary(full["train"]), "test_run": _run_summary(full["test"])})
    return out


@app.get("/api/saved")
def get_saved(dataset: str | None = None, mode: Literal["current", "all"] = Query("current", alias="versions")):
    """Reti salvate (o quelle di un dataset) con architettura, strati, impostazioni e ultimi risultati.

    ``versions=current`` (default): una voce per (dataset, rete), la versione corrente. ``versions=all``: tutte
    le versioni, per ogni rete la corrente prima e poi dalla piu' recente."""
    if dataset is not None:
        if not data.valid_id(dataset):
            raise HTTPException(400, "Identificativo dataset non valido")
        if not data.dataset_exists(dataset) and not versions.has_models(dataset):
            raise HTTPException(404, f"Dataset '{dataset}' non trovato")
    out = []
    for ds in [dataset] if dataset else pipeline.saved_datasets():
        for kind in KINDS:
            out += _network_entries(ds, kind, current_only=mode == "current")
    return out


def _check_pair(dataset: str, version: str) -> None:
    if not data.valid_id(dataset):
        raise HTTPException(400, "Identificativo dataset non valido")
    _check_version(version)


def _missing_version(dataset: str, network: str, version: str) -> HTTPException:
    return HTTPException(404, f"Nessuna versione '{version}' della rete '{network}' per il dataset '{dataset}'")


@app.patch("/api/models/{dataset}/{network}/{version}")
def patch_saved_version(dataset: str, network: Kind, version: str, body: VersionPatch):
    """Etichetta e note di una versione (stanno in un file accanto alla rete, non nello storico)."""
    _check_pair(dataset, version)
    if versions.resolve(dataset, network, version) is None:
        raise _missing_version(dataset, network, version)
    versions.update_sidecar(dataset, network, version,
                            {k: (getattr(body, k) or "").strip() for k in body.model_fields_set})
    entries = _network_entries(dataset, network, only=version)
    if not entries:  # cancellata nel frattempo
        raise _missing_version(dataset, network, version)
    return entries[0]


@app.delete("/api/models/{dataset}/{network}/{version}")
def delete_saved_version(dataset: str, network: Kind, version: str):
    """Cancella una versione. Se e' la corrente, la piu' recente tra le archiviate ne prende il posto."""
    _check_pair(dataset, version)
    ref = versions.resolve(dataset, network, version)
    if ref is None:
        raise _missing_version(dataset, network, version)
    if ref.current and manager.is_active(f"{network} @ {dataset}"):
        raise HTTPException(409, "Addestramento in corso per questa rete: attendi la fine prima di cancellarla")
    res = versions.delete_version(dataset, network, version)
    if res is None:
        raise _missing_version(dataset, network, version)
    return {"deleted": f"{dataset}/{network}/{version}", "promoted": res["promoted"]}


@app.delete("/api/models/{dataset}/{network}")
def delete_saved_model(dataset: str, network: Kind):
    """Cancella la rete corrente (se ci sono versioni archiviate la piu' recente diventa la corrente)."""
    if not data.valid_id(dataset):
        raise HTTPException(400, "Identificativo dataset non valido")
    if manager.is_active(f"{network} @ {dataset}"):
        raise HTTPException(409, "Addestramento in corso per questa rete: attendi la fine prima di cancellarla")
    if not pipeline.delete_model(dataset, network):
        raise HTTPException(404, f"Nessuna rete '{network}' salvata per il dataset '{dataset}'")
    return {"deleted": f"{dataset}/{network}"}


@app.post("/api/train")
def start_training(req: TrainRequest):
    _check_dataset(req.dataset)
    if req.network == "autoencoder" and req.enc2 > req.enc1:
        raise HTTPException(
            422, "Number of features in the first encoder cannot be lower than in the second encoder")
    label = f"{req.network} @ {req.dataset}"
    running = manager.active(label)
    if running is not None:  # due training della stessa rete si pesterebbero sul file salvato
        # detail resta una stringa: il frontend la mostra cosi' com'e'. L'id serve a riprendere il job esistente
        raise HTTPException(409, f"Addestramento di {label} gia' in corso o in coda", headers={"X-Job-Id": running.id})
    tuning = pipeline.recommended(req.network)
    tuning.update({k: getattr(req, k) for k in tuning if getattr(req, k) is not None})
    opts = pipeline.TrainOptions(
        dataset=req.dataset, kind=req.network, balance=req.balance,
        specification=req.specification, group=req.classification == "group",
        epochs=req.epochs, enc1=req.enc1, enc2=req.enc2,
        context=req.context, calibrate=req.calibrate, split=req.split, seq_len=req.seq_len,
        seed=req.seed, **tuning,
    )

    def work(job):
        started = time.perf_counter()
        result = pipeline.train(job, opts)
        result["run_id"] = _record(
            "train", req, result, duration_s=time.perf_counter() - started,
            history=job.snapshot()["history"])
        return result

    job = manager.submit(label, work, info={"dataset": req.dataset, "network": req.network,
                                            "action": "train", "epochs_requested": req.epochs})
    return job.snapshot()


@app.get("/api/architecture/{network}")
def architecture(network: Kind, enc1: int = Query(25), enc2: int = Query(25),
                 context: bool = True, seq_len: int = Query(1, ge=1, le=120)):
    """Architettura di una rete con le impostazioni date (strati, parametri, ingressi), anche se non e' addestrata."""
    if enc1 not in (25, 20, 15) or enc2 not in (25, 20, 15, 10):
        raise HTTPException(422, "enc1 deve essere 25, 20 o 15; enc2 25, 20, 15 o 10")
    try:
        return pipeline.describe_architecture(network, enc1, enc2, context, seq_len)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/train/defaults")
def train_defaults():
    """Impostazioni di ottimizzazione consigliate per ogni rete (quelle usate se la richiesta le omette)."""
    return {kind: pipeline.recommended(kind) for kind in KINDS}


@app.post("/api/test")
def test_network(req: TestRequest):
    _check_dataset(req.dataset)
    if req.version is not None:
        _check_version(req.version)
    if req.model_dataset is not None:
        if not data.valid_id(req.model_dataset):
            raise HTTPException(400, "Identificativo dataset non valido")
        if req.model_dataset == req.dataset:
            req.model_dataset = None  # stesso dataset: e' il test normale
        elif not versions.has_models(req.model_dataset):
            raise HTTPException(404, f"Nessuna rete salvata per il dataset '{req.model_dataset}'")
    try:
        result = pipeline.test_saved(req.dataset, req.network, req.balance,
                                     req.classification == "group", req.version, req.model_dataset)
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
            enc2=req.enc2 if train else result["meta"].get("enc2"),
            model_version=result["meta"].get("version"),
            model_dataset=None if train else req.model_dataset, **extra)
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


@app.get("/api/jobs")
def list_jobs(active: bool = False):
    """Job noti (dal piu' recente), senza curva di loss ne' risultato. ``active=true``: solo in coda o in corso.
    Serve a riprendere l'avanzamento dopo aver ricaricato la pagina."""
    return [j.summary() for j in manager.list(active_only=active)]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, history: bool = True):
    """Stato di un job. ``history=false`` omette la curva di loss (utile per chi interroga spesso)."""
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Job non trovato")
    return job.snapshot(history=history)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Job non trovato")
    job.cancel()
    return job.snapshot()


@app.get("/api/health")
def health():
    return {"ok": True, "networks": list(KINDS),
            "features": ["model_versions", "layers", "job_list", "train_defaults", "warnings", "cross_dataset_test"]}


# Se il frontend e' stato compilato (npm run build) viene servito dallo stesso processo.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
