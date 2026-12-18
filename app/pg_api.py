"""API ``/api/pg``: salvataggio su PostgreSQL di run, reti addestrate e dataset."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response

from . import data, db, pgdb, pipeline, versions
from .config import DATA_DIR, MODELS_DIR
from .models import KINDS

router = APIRouter(prefix="/api/pg", tags=["postgresql"])


def _check_dataset_id(dataset_id: str) -> None:
    if not data.valid_id(dataset_id) or dataset_id in (data.SYNTHETIC_ID, data.COMBINED_ID):
        raise HTTPException(400, "Identificativo dataset non valido (sintetico e combinato non hanno file)")


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise HTTPException(400, f"Rete sconosciuta: {kind}")


def _store_model(dataset: str, kind: str) -> dict:
    path = pipeline.model_path(dataset, kind)
    if not path.exists():
        raise HTTPException(404, f"Nessuna rete '{kind}' salvata per il dataset '{dataset}'")
    raw = versions.read_bytes(path)  # una sola lettura: i byte salvati sono quelli di cui si legge il meta
    meta = versions.load_checkpoint(raw)["meta"]
    return pgdb.save_model(dataset, kind, raw, meta)


def _store_dataset(dataset_id: str) -> dict:
    path = data.dataset_path(dataset_id)
    if not path.exists():
        raise HTTPException(404, f"Dataset '{dataset_id}' non trovato")
    return pgdb.save_dataset(dataset_id, path.read_bytes())


@router.get("/health")
def pg_health():
    return {"ok": True, "server_version": pgdb.server_version()}


@router.post("/sync")
def sync_all():
    """Copia su PostgreSQL tutto ciò che è salvato in locale: storico, reti e dataset."""
    runs = {"inserted": 0, "existing": 0}
    for run in db.all_runs():
        _, inserted = pgdb.save_run(run)
        runs["inserted" if inserted else "existing"] += 1

    models = []
    for folder in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir() and data.valid_id(p.name)):
        for kind in KINDS:
            if (folder / f"{kind}.pt").exists():
                models.append(_store_model(folder.name, kind))

    datasets = [_store_dataset(d["id"]) for d in data.list_datasets() if d["source"] == "file"]
    return {"runs": runs, "models": models, "datasets": datasets}


# ---------------------------------------------------------------- run
@router.post("/runs/{run_id}")
def save_run(run_id: int):
    """Salva su PostgreSQL un run dello storico locale (idempotente)."""
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(404, "Esecuzione non trovata")
    pg_id, inserted = pgdb.save_run(run)
    return {"id": pg_id, "source_run_id": run_id, "inserted": inserted}


@router.get("/runs")
def list_runs(dataset: str | None = None, limit: int = 50):
    return pgdb.list_runs(dataset, limit)


@router.get("/runs/{run_id}")
def get_run(run_id: int):
    run = pgdb.get_run(run_id)
    if run is None:
        raise HTTPException(404, "Esecuzione non trovata")
    return run


@router.delete("/runs/{run_id}")
def delete_run(run_id: int):
    if not pgdb.delete_run(run_id):
        raise HTTPException(404, "Esecuzione non trovata")
    return {"deleted": run_id}


# ---------------------------------------------------------------- reti
@router.post("/models/{dataset}/{kind}")
def save_model(dataset: str, kind: str):
    _check_dataset_id(dataset)
    _check_kind(kind)
    return _store_model(dataset, kind)


@router.get("/models")
def list_models(dataset: str | None = None):
    return pgdb.list_models(dataset)


@router.get("/models/{dataset}/{kind}")
def download_model(dataset: str, kind: str):
    _check_dataset_id(dataset)
    _check_kind(kind)
    content = pgdb.get_model_file(dataset, kind)
    if content is None:
        raise HTTPException(404, "Rete non trovata su PostgreSQL")
    return Response(content, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{dataset}-{kind}.pt"'})


@router.delete("/models/{dataset}/{kind}")
def delete_model(dataset: str, kind: str):
    _check_dataset_id(dataset)
    _check_kind(kind)
    if not pgdb.delete_model(dataset, kind):
        raise HTTPException(404, "Rete non trovata su PostgreSQL")
    return {"deleted": f"{dataset}/{kind}"}


# ---------------------------------------------------------------- dataset
@router.post("/datasets/{dataset_id}")
def save_dataset(dataset_id: str):
    _check_dataset_id(dataset_id)
    return _store_dataset(dataset_id)


@router.get("/datasets")
def list_datasets():
    return pgdb.list_datasets()


@router.get("/datasets/{dataset_id}")
def download_dataset(dataset_id: str):
    _check_dataset_id(dataset_id)
    content = pgdb.get_dataset_file(dataset_id)
    if content is None:
        raise HTTPException(404, "Dataset non trovato su PostgreSQL")
    return Response(content, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{dataset_id}.mat"'})


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str):
    _check_dataset_id(dataset_id)
    if not pgdb.delete_dataset(dataset_id):
        raise HTTPException(404, "Dataset non trovato su PostgreSQL")
    return {"deleted": dataset_id}
