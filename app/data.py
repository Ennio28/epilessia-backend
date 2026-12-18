"""Caricamento dataset, etichettatura delle classi e split train/test.

Porting di ``indexing_target.m`` e ``loadDataset.m``.

Classi (0-based, in MATLAB erano 1..3):
    0 = interictale, 1 = pre-ictale, 2 = ictale

Come da report del progetto originale, il post-ictale (300 punti dopo ogni crisi)
e' considerato interictale.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import lfilter

from .config import DATA_DIR

N_FEATURES = 29
PRE_LEN = 900    # 15 minuti prima della crisi (1 vettore al secondo)
POST_LEN = 300   # 5 minuti dopo la crisi
TRAIN_RATIO = 0.75

INTERICTAL, PREICTAL, ICTAL = 0, 1, 2
CLASS_NAMES = ("interictal", "preictal", "ictal")

SYNTHETIC_ID = "synthetic"
COMBINED_ID = "all"   # dataset virtuale: tutti i pazienti di DATA_DIR insieme (vedi combined_split)
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


# --------------------------------------------------------------------------- #
# Etichettatura
# --------------------------------------------------------------------------- #
def seizure_bounds(trg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indici di inizio (incluso) e fine (escluso) di ogni crisi in ``Trg``."""
    d = np.diff(np.concatenate([[0], (trg > 0).astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def index_target(trg: np.ndarray) -> np.ndarray:
    """Da Trg binario (0/1) alle 3 classi interictale / pre-ictale / ictale."""
    trg = np.asarray(trg).reshape(-1) > 0
    labels = np.full(trg.shape[0], INTERICTAL, dtype=np.int64)
    starts, _ = seizure_bounds(trg)
    for s in starts:
        labels[max(0, s - PRE_LEN):s] = PREICTAL
    labels[trg] = ICTAL  # l'ictale ha sempre la precedenza sul pre-ictale
    return labels


# --------------------------------------------------------------------------- #
# Lettura .mat
# --------------------------------------------------------------------------- #
def read_mat(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        m = sio.loadmat(str(path))
        feats, trg = m["FeatVectSel"], m["Trg"]
    except KeyError as e:
        raise ValueError("Il file .mat deve contenere le variabili FeatVectSel e Trg") from e
    except NotImplementedError:  # MATLAB v7.3 (HDF5)
        try:
            import h5py
        except ImportError as e:
            raise ValueError("File MATLAB v7.3: installa h5py per leggerlo") from e
        with h5py.File(path, "r") as f:
            if "FeatVectSel" not in f or "Trg" not in f:
                raise ValueError("Il file .mat deve contenere le variabili FeatVectSel e Trg")
            feats, trg = np.array(f["FeatVectSel"]).T, np.array(f["Trg"]).T

    feats = np.asarray(feats, dtype=np.float32)
    if feats.ndim != 2:
        raise ValueError("FeatVectSel deve essere una matrice 2D")
    if feats.shape[1] != N_FEATURES and feats.shape[0] == N_FEATURES:
        feats = feats.T
    if feats.shape[1] != N_FEATURES:
        raise ValueError(f"FeatVectSel deve avere {N_FEATURES} feature per vettore, trovate {feats.shape[1]}")
    trg = np.asarray(trg).reshape(-1)
    if trg.shape[0] != feats.shape[0]:
        raise ValueError("Trg e FeatVectSel hanno lunghezze diverse")
    if not np.isin(trg, (0, 1)).all():
        raise ValueError("Trg deve contenere solo 0 e 1")
    if not trg.any():
        raise ValueError("Il dataset non contiene crisi (Trg e' tutto a 0)")
    if not np.isfinite(feats).all():
        raise ValueError("FeatVectSel contiene NaN/Inf")
    return feats, trg.astype(np.int8)


# --------------------------------------------------------------------------- #
# Dataset sintetico (demo, per chi non ha i dati EPILEPSIAE)
# --------------------------------------------------------------------------- #
def make_synthetic(seed: int = 7, n_seizures: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """Genera 29 feature "tipo spettro EEG" con deriva pre-ictale e shift ictale."""
    rng = np.random.default_rng(seed)
    gaps = rng.integers(2200, 4200, n_seizures)
    durs = rng.integers(45, 130, n_seizures)
    total = int(gaps.sum() + durs.sum() + 1500)

    trg = np.zeros(total, dtype=np.int8)
    pre_amp = np.zeros(total)
    ict_amp = np.zeros(total)
    pos = 0
    for g, d in zip(gaps, durs):
        pos += int(g)
        pre_amp[pos - PRE_LEN:pos] = np.linspace(0.0, 1.0, PRE_LEN)
        trg[pos:pos + d] = 1
        ict_amp[pos:pos + d] = 1.0
        end = pos + int(d)
        ict_amp[end:end + POST_LEN] = 0.8 * np.exp(-np.arange(POST_LEN) / 80.0)
        pos = end

    base = rng.uniform(0.25, 0.75, N_FEATURES)
    d_pre = rng.normal(size=N_FEATURES)
    d_ict = rng.normal(size=N_FEATURES)
    phase = rng.uniform(0, 2 * np.pi, N_FEATURES)
    t = np.arange(total)

    noise = lfilter([1.0], [1.0, -0.9], rng.normal(scale=0.03, size=(total, N_FEATURES)), axis=0)
    noise *= (1.0 + 2.0 * ict_amp)[:, None]
    circadian = 0.05 * np.sin(2 * np.pi * t[:, None] / 7000.0 + phase)

    feats = (base + circadian + noise
             + 0.07 * pre_amp[:, None] * d_pre
             + 0.35 * ict_amp[:, None] * d_ict)
    return np.abs(feats).astype(np.float32), trg


# --------------------------------------------------------------------------- #
# Registro dei dataset
# --------------------------------------------------------------------------- #
def valid_id(dataset_id: str) -> bool:
    return bool(_ID_RE.match(dataset_id))


def dataset_path(dataset_id: str) -> Path:
    if not valid_id(dataset_id):
        raise ValueError("Identificativo dataset non valido")
    return DATA_DIR / f"{dataset_id}.mat"


@lru_cache(maxsize=4)
def _load_cached(dataset_id: str, mtime: float) -> tuple[np.ndarray, np.ndarray]:
    if dataset_id == SYNTHETIC_ID:
        return make_synthetic()
    return read_mat(dataset_path(dataset_id))


def load_dataset(dataset_id: str) -> tuple[np.ndarray, np.ndarray]:
    if dataset_id == SYNTHETIC_ID:
        return _load_cached(dataset_id, 0.0)
    if dataset_id == COMBINED_ID:
        raise ValueError("Il dataset combinato non e' una serie unica: usa split_dataset()")
    path = dataset_path(dataset_id)
    if not path.exists():
        raise FileNotFoundError(f"Dataset '{dataset_id}' non trovato")
    return _load_cached(dataset_id, path.stat().st_mtime)


def patient_ids() -> list[str]:
    """Dataset su file (pazienti reali), in ordine alfabetico."""
    return [p.stem for p in sorted(DATA_DIR.glob("*.mat"))
            if valid_id(p.stem) and p.stem not in (SYNTHETIC_ID, COMBINED_ID)]


def dataset_exists(dataset_id: str) -> bool:
    if dataset_id == SYNTHETIC_ID:
        return True
    if dataset_id == COMBINED_ID:
        return len(patient_ids()) >= 2
    return valid_id(dataset_id) and dataset_path(dataset_id).exists()


def list_datasets() -> list[dict]:
    out = [{"id": SYNTHETIC_ID, "name": "Synthetic demo", "source": "synthetic"}]
    patients = patient_ids()
    out += [{"id": p, "name": f"Patient {p}", "source": "file"} for p in patients]
    if len(patients) >= 2:
        out.append({"id": COMBINED_ID, "name": f"All patients ({len(patients)})", "source": "combined",
                    "patients": patients})
    return out


def _mtime(dataset_id: str) -> float:
    return 0.0 if dataset_id == SYNTHETIC_ID else dataset_path(dataset_id).stat().st_mtime


@lru_cache(maxsize=32)
def _info_cached(dataset_id: str, mtime: float) -> dict:
    feats, trg = load_dataset(dataset_id)
    starts, _ = seizure_bounds(trg)
    labels = index_target(trg)
    return {
        "samples": int(len(trg)),
        "seizures": int(len(starts)),
        "hours": round(len(trg) / 3600, 1),
        "class_counts": {n: int((labels == i).sum()) for i, n in enumerate(CLASS_NAMES)},
    }


def dataset_info(dataset_id: str) -> dict:
    """Statistiche del dataset, in cache per (id, mtime): l'elenco non rilegge tutti i .mat a ogni chiamata."""
    if dataset_id == COMBINED_ID:
        parts = [dataset_info(p) for p in patient_ids()]
        return {
            "samples": sum(p["samples"] for p in parts),
            "seizures": sum(p["seizures"] for p in parts),
            "hours": round(sum(p["samples"] for p in parts) / 3600, 1),
            "class_counts": {n: sum(p["class_counts"][n] for p in parts) for n in CLASS_NAMES},
        }
    if dataset_id != SYNTHETIC_ID and not dataset_path(dataset_id).exists():
        raise FileNotFoundError(f"Dataset '{dataset_id}' non trovato")
    return dict(_info_cached(dataset_id, _mtime(dataset_id)))


# --------------------------------------------------------------------------- #
# Split train / validazione / test
# --------------------------------------------------------------------------- #
VAL_RATIO = 0.20  # ultima parte (cronologica) del blocco di training, riservata alla validazione


@dataclass
class Split:
    """Serie contigua [0:end) divisa in blocchi cronologici: fit | validazione | test.

    ``x`` resta una serie intera cosi' le feature di contesto (causali) si calcolano una volta
    sola; il bilanciamento seleziona poi solo le righe di ``fit_idx``.
    """
    x: np.ndarray            # feature grezze, (end, 29)
    y: np.ndarray            # classi, (end,)
    fit_idx: np.ndarray      # indici usati per addestrare (bilanciati se richiesto)
    n_fit_block: int         # fine del blocco di fit (naturale, non bilanciato)
    n_train: int             # fine del blocco di training (= inizio del test)

    @property
    def val(self) -> slice:
        return slice(self.n_fit_block, self.n_train)

    @property
    def test(self) -> slice:
        return slice(self.n_train, len(self.y))

    # viste comode (grezze) usate da test e statistiche
    @property
    def x_train(self) -> np.ndarray: return self.x[self.fit_idx]
    @property
    def y_train(self) -> np.ndarray: return self.y[self.fit_idx]
    @property
    def x_val(self) -> np.ndarray: return self.x[self.val]
    @property
    def y_val(self) -> np.ndarray: return self.y[self.val]
    @property
    def x_test(self) -> np.ndarray: return self.x[self.test]
    @property
    def y_test(self) -> np.ndarray: return self.y[self.test]


def make_split(feats: np.ndarray, trg: np.ndarray, balance: bool) -> Split:
    """75% iniziale per il training (di cui l'ultimo 20% per la validazione), 25% finale per il test.

    Con ``balance`` il fit contiene tutti i campioni "di crisi" (pre-ictale, ictale e i 300 punti
    post-ictali) piu' un ugual numero di interictali presi a intervalli regolari. La validazione
    e il test non vengono mai bilanciati.
    """
    labels = index_target(trg)
    ictal_pos = np.flatnonzero(labels == ICTAL)
    n = len(labels)
    end = min(int(ictal_pos[-1]) + POST_LEN + 1, n)  # niente dati dopo l'ultimo post-ictale
    n_train = int(round(end * TRAIN_RATIO))
    if n_train < 10 or end - n_train < 1:
        raise ValueError("Dataset troppo corto per essere diviso in train/test")
    n_fit = int(n_train * (1 - VAL_RATIO))

    if balance:
        zone = np.zeros(n_fit, dtype=bool)
        starts, ends = seizure_bounds(trg)
        for s, e in zip(starts, ends):
            if s < n_fit:
                zone[max(0, s - PRE_LEN):min(n_fit, e + POST_LEN)] = True
        candidates = np.flatnonzero(~zone)
        k = min(len(candidates), int(zone.sum()))
        picked = candidates[np.linspace(0, len(candidates) - 1, k).astype(int)] if k else candidates[:0]
        fit_idx = np.sort(np.concatenate([np.flatnonzero(zone), picked]))
    else:
        fit_idx = np.arange(n_fit)

    return Split(feats[:end], labels[:end], fit_idx, n_fit, n_train)


def _robust_normalize(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(x - mediana) / MAD con le statistiche di ``ref``: rende confrontabili pazienti con scale diverse."""
    med = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - med), axis=0) + 1e-6
    return ((x - med) / mad).astype(np.float32)


def combined_split(balance: bool, ids: list[str] | None = None) -> Split:
    """Tutti i pazienti insieme, senza mescolare passato e futuro di nessuno.

    Ogni paziente viene diviso con ``make_split`` (fit | validazione | test cronologici) e normalizzato
    con le statistiche del *proprio* blocco di fit; poi si concatenano tutti i fit, tutte le validazioni
    e tutti i test. Il test contiene cosi' la parte finale di ogni paziente. Le etichette restano quelle
    di ciascun paziente (nessuna crisi "finta" ai punti di giunzione).
    """
    ids = patient_ids() if ids is None else ids
    if len(ids) < 2:
        raise ValueError("Servono almeno due dataset di pazienti per il dataset combinato")
    blocks: dict[str, list] = {"fit_x": [], "fit_y": [], "fit_idx": [], "val_x": [], "val_y": [],
                               "test_x": [], "test_y": []}
    offset = 0
    for pid in ids:
        s = make_split(*load_dataset(pid), balance)
        x = _robust_normalize(s.x, s.x[:s.n_fit_block])
        blocks["fit_x"].append(x[:s.n_fit_block])
        blocks["fit_y"].append(s.y[:s.n_fit_block])
        blocks["fit_idx"].append(s.fit_idx + offset)
        blocks["val_x"].append(x[s.val])
        blocks["val_y"].append(s.y[s.val])
        blocks["test_x"].append(x[s.test])
        blocks["test_y"].append(s.y[s.test])
        offset += s.n_fit_block
    n_fit = offset
    n_train = n_fit + sum(len(v) for v in blocks["val_y"])
    x = np.concatenate(blocks["fit_x"] + blocks["val_x"] + blocks["test_x"])
    y = np.concatenate(blocks["fit_y"] + blocks["val_y"] + blocks["test_y"])
    return Split(x, y, np.concatenate(blocks["fit_idx"]), n_fit, n_train)


def split_dataset(dataset_id: str, balance: bool) -> Split:
    """Split train/validazione/test di un dataset (anche quello combinato)."""
    if dataset_id == COMBINED_ID:
        return combined_split(balance)
    return make_split(*load_dataset(dataset_id), balance)


@dataclass
class Scaler:
    """Normalizzazione min-max delle versioni precedenti (serve solo a caricare reti vecchie)."""
    lo: np.ndarray
    hi: np.ndarray
    context: tuple = ()

    @property
    def n_base(self) -> int:
        return len(self.lo)

    n_features = n_base

    def __call__(self, x: np.ndarray, *, context: bool = True) -> np.ndarray:
        return ((x - self.lo) / (self.hi - self.lo + 1e-8)).astype(np.float32)

    @classmethod
    def from_dict(cls, d: dict) -> "Scaler":
        return cls(np.asarray(d["lo"], dtype=np.float32), np.asarray(d["hi"], dtype=np.float32))
