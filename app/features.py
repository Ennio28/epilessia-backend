"""Preprocessing delle feature EEG (sostituisce la normalizzazione min-max).

Le 29 feature sono potenze spettrali con code pesantissime (skewness mediana 30-150, massimi
centinaia di volte sopra la mediana): con min-max quasi tutti i campioni finiscono schiacciati
vicino a 0. Qui si usa invece:

1. ``arcsinh((x - mediana) / MAD)``: comprime le code mantenendo il segno;
2. z-score sulle statistiche del training.

Opzionalmente si aggiungono feature di *contesto temporale* calcolate in modo **causale**
(ogni valore dipende solo dal passato), cosi' non ci sono fughe di dati dal futuro.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Operazioni di contesto: ("mean", w) = media mobile causale su w campioni;
# ("detrend", w) = x meno la media mobile su w campioni (toglie la deriva lenta).
ContextOp = tuple[str, int]


def causal_mean(x: np.ndarray, window: int, seg_start: np.ndarray | None = None) -> np.ndarray:
    """Media mobile causale (finestra espansa all'inizio della serie).

    ``seg_start[t]`` = inizio del pezzo contiguo che contiene t: la media non guarda oltre quel punto.
    """
    squeeze = x.ndim == 1
    x2 = x[:, None] if squeeze else x
    c = np.cumsum(np.vstack([np.zeros((1, x2.shape[1]), dtype=np.float64), x2]), axis=0)
    idx = np.arange(1, len(x2) + 1)
    lo = np.maximum(idx - window, 0)
    if seg_start is not None:
        lo = np.maximum(lo, seg_start)
    out = ((c[idx] - c[lo]) / (idx - lo)[:, None]).astype(np.float32)
    return out[:, 0] if squeeze else out


def apply_context(x: np.ndarray, ops: tuple[ContextOp, ...], seg_start: np.ndarray | None = None) -> np.ndarray:
    if not ops:
        return x
    parts = [x]
    for kind, w in ops:
        if kind == "mean":
            parts.append(causal_mean(x, w, seg_start))
        elif kind == "detrend":
            parts.append(x - causal_mean(x, w, seg_start))
        else:
            raise ValueError(f"Operazione di contesto sconosciuta: {kind}")
    return np.hstack(parts)


@dataclass
class Preprocessor:
    median: np.ndarray
    mad: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    context: tuple[ContextOp, ...] = field(default_factory=tuple)

    @classmethod
    def fit(cls, x: np.ndarray, context: tuple[ContextOp, ...] = ()) -> "Preprocessor":
        med = np.median(x, axis=0)
        mad = np.median(np.abs(x - med), axis=0) + 1e-6
        z = np.arcsinh((x - med) / mad)
        return cls(med.astype(np.float32), mad.astype(np.float32),
                   z.mean(axis=0).astype(np.float32), (z.std(axis=0) + 1e-6).astype(np.float32),
                   tuple(context))

    def base(self, x: np.ndarray) -> np.ndarray:
        z = np.arcsinh((x - self.median) / self.mad)
        return ((z - self.mean) / self.std).astype(np.float32)

    def __call__(self, x: np.ndarray, *, context: bool = True, seg_start: np.ndarray | None = None) -> np.ndarray:
        """``x`` deve essere una serie temporale contigua (il contesto guarda indietro nel tempo), oppure
        piu' pezzi contigui con ``seg_start`` (vedi ``Split.piece_start``)."""
        z = self.base(x)
        return apply_context(z, self.context, seg_start) if context else z

    @property
    def n_base(self) -> int:
        return len(self.median)

    @property
    def n_features(self) -> int:
        return self.n_base * (1 + len(self.context))

    def to_dict(self) -> dict:
        return {"median": self.median.tolist(), "mad": self.mad.tolist(), "mean": self.mean.tolist(),
                "std": self.std.tolist(), "context": [list(op) for op in self.context]}

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocessor":
        a = lambda k: np.asarray(d[k], dtype=np.float32)  # noqa: E731
        return cls(a("median"), a("mad"), a("mean"), a("std"),
                   tuple((str(k), int(w)) for k, w in d.get("context", [])))
