"""Versioni delle reti salvate.

Per ogni coppia (dataset, rete) ``<dataset>/<rete>.pt`` e' la versione **corrente** (e' quello che leggono
"Test", la sincronizzazione PostgreSQL e ``/api/pg``). Quando un nuovo training la sostituisce, il file vecchio
resta in ``<dataset>/.versions/<rete>/<versione>.pt``. Accanto a ogni versione, corrente compresa, un sidecar
``<versione>.json`` con etichetta e note: sta nella cartella ``.versions`` anche per la corrente, cosi' non
si sposta quando la rete viene archiviata ne' quando un'archiviata viene promossa.

``versione`` e' un id opaco derivato da ``meta.trained_at`` (``20261218T110316Z``, UTC), con suffisso ``-2``,
``-3``... se collide. Per i file senza ``meta.version`` (reti salvate prima) si ricava da ``trained_at`` senza
riscrivere il file. ``.versions`` non e' un id dataset valido (``valid_id`` non ammette il punto), quindi
``saved_datasets`` e la sincronizzazione PostgreSQL la ignorano.
"""
from __future__ import annotations

import copy
import io
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import config, data
from .models import KINDS

log = logging.getLogger("epilessia")

VERSION_RE = re.compile(r"^\d{8}T\d{6}Z(?:-\d{1,3})?$")
VERSIONS_DIR = ".versions"
_TMP_MARK = ".tmp-"

# Scritture (salvataggio, promozione, cancellazione, sidecar) una alla volta; le letture non lo prendono.
_LOCK = threading.RLock()
# Su Windows un file aperto in lettura non si puo' sostituire: chi legge un file di rete (lettura dei byte, mai
# il parsing) e chi lo sostituisce/cancella si alternano su questo lock brevissimo. ``_retry`` copre invece
# gli altri processi (antivirus, indicizzatore).
_IO = threading.Lock()


def valid_version(version: str) -> bool:
    return bool(VERSION_RE.match(version))


# --------------------------------------------------------------------------- #
# Identificativi e percorsi
# --------------------------------------------------------------------------- #
def _parse_time(value) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def version_from_meta(trained_at: str | None, mtime: float | None = None) -> str:
    """``trained_at`` (ISO) -> ``%Y%m%dT%H%M%SZ`` in UTC. Se manca o non e' leggibile, ripiego sulla data
    di modifica del file e, in mancanza, su adesso."""
    t = _parse_time(trained_at) if trained_at else None
    if t is None:
        t = datetime.fromtimestamp(mtime, timezone.utc) if mtime is not None else datetime.now(timezone.utc)
    return t.strftime("%Y%m%dT%H%M%SZ")


def version_key(version: str) -> tuple[str, int]:
    """Ordine cronologico: stessa data, il suffisso ``-N`` e' piu' recente (``-10`` dopo ``-2``)."""
    base, _, suffix = version.partition("-")
    return base, int(suffix) if suffix else 1


def current_path(dataset: str, kind: str) -> Path:
    if not data.valid_id(dataset) or kind not in KINDS:
        raise ValueError("Dataset o rete non valida")
    return config.MODELS_DIR / dataset / f"{kind}.pt"


def archive_dir(dataset: str, kind: str) -> Path:
    return current_path(dataset, kind).parent / VERSIONS_DIR / kind


def _check_version(version: str) -> None:
    if not valid_version(version):
        raise ValueError("Versione non valida")


def archive_path(dataset: str, kind: str, version: str) -> Path:
    _check_version(version)
    return archive_dir(dataset, kind) / f"{version}.pt"


def sidecar_path(dataset: str, kind: str, version: str) -> Path:
    _check_version(version)
    return archive_dir(dataset, kind) / f"{version}.json"


# --------------------------------------------------------------------------- #
# Operazioni sui file (con i tentativi che servono su Windows)
# --------------------------------------------------------------------------- #
def _retry(fn, *args):
    """Su Windows ``os.replace``/``unlink``/``open`` falliscono con PermissionError per qualche millisecondo se
    qualcun altro sta leggendo o sostituendo lo stesso file: si riprova con una breve attesa crescente."""
    for attempt in range(40):
        try:
            return fn(*args)
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(min(0.01 * (attempt + 1), 0.1))


def _replace(src: Path, dst: Path) -> None:
    with _IO:
        _retry(os.replace, src, dst)


def _unlink(path: Path) -> None:
    try:
        with _IO:
            _retry(path.unlink)
    except FileNotFoundError:
        pass


def _tmp_name(path: Path) -> Path:
    return path.with_name(f"{path.name}{_TMP_MARK}{uuid.uuid4().hex[:8]}")


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(path)
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        _replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _archive_copy(src: Path, dst: Path) -> None:
    """Archivia ``src`` in ``dst`` senza toccarlo: hard link (nessuna copia), altrimenti copia atomica."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return
    except OSError:  # filesystem senza hard link (alcuni volumi Docker, FAT...)
        pass
    tmp = _tmp_name(dst)
    try:
        shutil.copy2(src, tmp)
        _replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def read_bytes(path: Path) -> bytes:
    """Contenuto di un file di rete in una sola lettura (poi si lavora sui byte, fuori dal lock)."""
    with _IO, _retry(open, path, "rb") as f:
        return f.read()


def load_checkpoint(raw: bytes) -> dict:
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


# --------------------------------------------------------------------------- #
# Lettura e cache dei metadati di un file
# --------------------------------------------------------------------------- #
_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_CACHE_MAX = 256
_cache_lock = threading.Lock()


def clear_cache() -> None:
    with _cache_lock:
        _CACHE.clear()


def describe_file(path: Path) -> dict:
    """Metadati di un file ``.pt`` senza istanziare la rete, in cache per (percorso, mtime, dimensione, inode).

    ``{meta (con version), version, trained_at, shapes, params, n_base, legacy, file_kb}``. In caso di
    miss il file viene letto una volta sola e la chiave e' presa sullo stesso handle, quindi corrisponde ai byte letti.
    """
    st = os.stat(path)
    key = (str(path), st.st_mtime_ns, st.st_size, st.st_ino)
    with _cache_lock:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return copy.deepcopy(hit)
    with _IO, _retry(open, path, "rb") as f:
        st = os.fstat(f.fileno())  # la chiave e' quella del file effettivamente letto
        key = (str(path), st.st_mtime_ns, st.st_size, st.st_ino)
        raw = f.read()
    ckpt = load_checkpoint(raw)
    meta = dict(ckpt["meta"])
    version = meta.get("version")
    if not (isinstance(version, str) and valid_version(version)):
        version = version_from_meta(meta.get("trained_at"), st.st_mtime)
    meta["version"] = version
    prep = ckpt.get("prep")
    n_base = len(prep["median"]) if prep else len(ckpt.get("scaler", {}).get("lo", [])) or data.N_FEATURES
    info = {
        "meta": meta, "version": version, "trained_at": meta.get("trained_at"),
        "shapes": {k: tuple(v.shape) for k, v in ckpt["state"].items()},
        "params": int(sum(v.numel() for v in ckpt["state"].values())),  # queste reti non hanno buffer
        "n_base": n_base, "legacy": "prep" not in ckpt, "file_kb": round(st.st_size / 1024, 1),
    }
    with _cache_lock:
        _CACHE[key] = info
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return copy.deepcopy(info)


# --------------------------------------------------------------------------- #
# Elenco e risoluzione delle versioni
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VersionRef:
    version: str
    path: Path
    current: bool


def list_versions(dataset: str, kind: str) -> list[VersionRef]:
    """Versioni di una rete: la corrente per prima, poi le archiviate dalla piu' recente.

    Un archivio con la stessa versione della corrente (hard link appena creato, o avanzo di un salvataggio
    interrotto) e' mostrato una volta sola, come corrente."""
    path = current_path(dataset, kind)
    refs: list[VersionRef] = []
    if path.is_file():
        try:
            current = describe_file(path)["version"]
        except Exception:  # noqa: BLE001 - file illeggibile: si tiene comunque il posto della versione
            log.exception("Rete non leggibile: %s", path)
            current = version_from_meta(None, path.stat().st_mtime)
        refs.append(VersionRef(current, path, True))
    folder = archive_dir(dataset, kind)
    if folder.is_dir():
        names = {p.stem for p in folder.glob("*.pt") if valid_version(p.stem)} - {r.version for r in refs}
        refs += [VersionRef(v, folder / f"{v}.pt", False) for v in sorted(names, key=version_key, reverse=True)]
    return refs


def resolve(dataset: str, kind: str, version: str | None = None) -> VersionRef | None:
    """La versione richiesta (``None`` = corrente) o ``None`` se non esiste."""
    refs = list_versions(dataset, kind)
    if version is None:
        return refs[0] if refs and refs[0].current else None
    return next((r for r in refs if r.version == version), None)


def has_models(dataset: str) -> bool:
    """Il dataset ha una cartella con almeno una rete (corrente o archiviata), anche senza il file ``.mat``."""
    return data.valid_id(dataset) and any(list_versions(dataset, k) for k in KINDS)


# --------------------------------------------------------------------------- #
# Etichetta e note (sidecar)
# --------------------------------------------------------------------------- #
def read_sidecar(dataset: str, kind: str, version: str) -> dict:
    """``{label, notes}`` di una versione. Un sidecar illeggibile o di un'altra versione e' ignorato."""
    try:
        raw = json.loads(sidecar_path(dataset, kind, version).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"label": None, "notes": None}
    if not isinstance(raw, dict) or raw.get("version") != version:
        return {"label": None, "notes": None}
    return {k: raw[k] if isinstance(raw.get(k), str) and raw[k] else None for k in ("label", "notes")}


def update_sidecar(dataset: str, kind: str, version: str, changes: dict) -> None:
    """Aggiorna solo i campi presenti in ``changes`` (``None`` o vuoto = cancella); senza testo il file sparisce."""
    with _LOCK:
        current = read_sidecar(dataset, kind, version)
        for key, value in changes.items():
            current[key] = value or None
        path = sidecar_path(dataset, kind, version)
        if current["label"] is None and current["notes"] is None:
            _unlink(path)
        else:
            _write_json_atomic(path, {
                "version": version, **current,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})


# --------------------------------------------------------------------------- #
# Scrittura, promozione e cancellazione
# --------------------------------------------------------------------------- #
def write_current(dataset: str, kind: str, ckpt: dict) -> str:
    """Salva ``ckpt`` come nuova versione corrente e restituisce la sua versione (scritta anche in ``meta``).

    La corrente non manca mai: si scrive prima su un file temporaneo (se fallisce non cambia niente), si
    archivia la vecchia con un hard link (o una copia) e solo alla fine il temporaneo sostituisce la corrente
    con un ``os.replace`` atomico."""
    path = current_path(dataset, kind)
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        taken = {r.version for r in list_versions(dataset, kind)}
        base = version_from_meta(ckpt["meta"].get("trained_at"))
        version, n = base, 1
        while version in taken:
            n += 1
            version = f"{base}-{n}"
        ckpt["meta"]["version"] = version
        tmp = _tmp_name(path)
        try:
            torch.save(ckpt, tmp)
            old = next((r for r in list_versions(dataset, kind) if r.current), None)
            if old is not None:
                dst = archive_path(dataset, kind, old.version)
                if not dst.exists():
                    _archive_copy(path, dst)
            _replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return version


def delete_version(dataset: str, kind: str, version: str) -> dict | None:
    """Cancella una versione (con il suo sidecar). ``None`` se non esiste; altrimenti ``{"promoted": v|None}``.

    Cancellando la corrente la piu' recente tra le archiviate prende il suo posto (``os.replace``, il sidecar
    non si sposta); se non ce ne sono, la rete sparisce."""
    with _LOCK:
        refs = list_versions(dataset, kind)
        ref = next((r for r in refs if r.version == version), None)
        if ref is None:
            return None
        _unlink(sidecar_path(dataset, kind, version))
        _unlink(ref.path)
        promoted = None
        if ref.current:
            rest = [r for r in refs if not r.current]
            if rest:
                _replace(rest[0].path, current_path(dataset, kind))
                promoted = rest[0].version
        folder = archive_dir(dataset, kind)
        for d in (folder, folder.parent):  # niente cartelle vuote in giro
            try:
                d.rmdir()
            except OSError:
                break
    return {"promoted": promoted}


def cleanup_tmp() -> int:
    """Elimina i temporanei lasciati da un salvataggio interrotto (da chiamare all'avvio)."""
    removed = 0
    with _LOCK:
        for folder in config.MODELS_DIR.glob("*"):
            if folder.is_dir() and data.valid_id(folder.name):
                for p in [*folder.glob(f"*{_TMP_MARK}*"), *folder.glob(f"{VERSIONS_DIR}/*/*{_TMP_MARK}*")]:
                    p.unlink(missing_ok=True)
                    removed += 1
    return removed


# --------------------------------------------------------------------------- #
# Attribuzione dei run dello storico alle versioni
# --------------------------------------------------------------------------- #
def attribute_runs(runs: list[dict], versions: list[tuple[str, str | None]]) -> dict[str, dict]:
    """Per ogni versione l'ultimo ``train`` e l'ultimo ``test`` dello storico: ``{versione: {train, test}}``.

    ``runs`` (dalla piu' recente) hanno ``id, created_at, action, model_version``; ``versions`` sono
    ``(versione, trained_at)``.
    * run con ``model_version``: attribuito a quella versione (ignorato se la versione non esiste piu');
    * run senza (storico precedente): alla versione con ``trained_at`` piu' recente ma <= ``created_at``;
      quelli precedenti alla versione piu' vecchia non sono di nessuna.
    """
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    ordered = sorted(((_parse_time(t) or epoch, version_key(v), v) for v, t in versions))
    out: dict[str, dict] = {v: {"train": None, "test": None} for _, _, v in ordered}
    for run in runs:
        version = run.get("model_version")
        if version is None:
            created = _parse_time(run["created_at"])
            owners = [v for t, _, v in ordered if created is not None and t <= created]
            version = owners[-1] if owners else None
        slot = out.get(version)
        if slot is not None and slot.get(run["action"], 0) is None:
            slot[run["action"]] = run
    return out
