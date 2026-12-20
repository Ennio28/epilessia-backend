"""Training, salvataggio, test e metriche (porting di ``train_NN.m`` e ``test_NN.m``).

Rispetto all'originale MATLAB:
* preprocessing robusto (arcsinh + z-score) e feature di contesto causali (``features.py``);
* split per numero di crisi (validazione e test hanno sempre almeno una crisi) e blocco di
  validazione cronologico per l'early stopping (si tiene la rete col miglior val loss);
* regola di decisione calibrata sulla validazione: punteggi smussati nel tempo (media causale) e
  una soglia per classe, al posto dell'argmax;
* AUC, indipendente dalla soglia, e metriche per evento (crisi previste/rilevate, falsi allarmi/ora).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from . import data, versions
from .config import MODELS_DIR
from .data import ICTAL, INTERICTAL, PREICTAL, Scaler, Split
from .features import Preprocessor, causal_mean
from .jobs import Job
from .models import CHUNK, KINDS, N_CLASSES, SEQ_LEN, WINDOW, StackedAutoencoder, build_model, layer_specs

log = logging.getLogger("epilessia")

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

# Iperparametri dell'originale che cambiano per praticita':
#  - Levenberg-Marquardt / SCG / sgdm(1000 epoche) -> Adam con poche epoche
#  - il numero di epoche e' configurabile dalla UI
LR = {"multilayer": 5e-3, "delays": 5e-3, "cnn": 1e-3, "lstm": 1e-3, "autoencoder": 5e-3}
BATCH = {"multilayer": 256, "delays": 4, "cnn": 32, "lstm": 128, "autoencoder": 256}

# Contesto temporale causale: media su 30 s + scostamento dalla baseline degli ultimi 30 min.
DEFAULT_CONTEXT: tuple[tuple[str, int], ...] = (("mean", 30), ("detrend", 1800))
# Il CNN vede gia' 29 istanti consecutivi: il contesto aggiuntivo non ha senso.
NO_CONTEXT_KINDS = ("cnn",)
# Reti addestrate con MSE (uscite lineari); le altre con cross-entropy (uscite = logit).
MSE_KINDS = ("multilayer", "delays")
# Finestre (in secondi) provate per lo smoothing causale dei punteggi, scelte sulla validazione.
SMOOTH_GRID = (1, 5, 15, 30, 60, 120)
# Allarmi separati da meno di questo intervallo contano come uno solo (metriche per evento).
MERGE_GAP_S = 60
EVAL_BATCH = 4096
# rete con ritardi: massimo numero di aggiornamenti per epoca (sui pazienti singoli il batch resta 4-5)
MAX_DELAY_STEPS = 300

ARCHITECTURE = {
    "multilayer": "{n} → 25 sigmoid → 3 linear (MSE)",
    "delays": "{n} → 10 sigmoid, recurrent with delays 1:2 → 3 linear (MSE)",
    "cnn": "1×{n}×29 window → conv 5×5 ×20 + ReLU → max-pool 2 → 3 (cross-entropy)",
    "lstm": "{seq}×{n} sequence → LSTM 75 → 3 (cross-entropy)",
    "autoencoder": "{n} → sparse AE {e1} → sparse AE {e2} → softmax 3 (cross-entropy)",
}


# Impostazioni di ottimizzazione consigliate per rete (usate se la richiesta di training non le specifica).
# Scelte con lo screening A/B appaiato (stesso paziente, rete e seed) descritto nel README: weight decay, rumore
# sugli input e learning rate a coseno NON hanno migliorato la generalizzazione (l'AUC pre-ictale resta uguale o
# scende), l'early stopping la lascia invariata e fa risparmiare tempo: e' l'unica impostazione attiva di default.
RECOMMENDED: dict[str, dict] = {
    kind: {"weight_decay": 0.0, "schedule": "none", "patience": 8, "noise": 0.0} for kind in KINDS}


def recommended(kind: str) -> dict:
    """Copia delle impostazioni consigliate per ``kind`` (``weight_decay``, ``schedule``, ``patience``, ``noise``)."""
    if kind not in RECOMMENDED:
        raise ValueError(f"Rete sconosciuta: {kind}")
    return dict(RECOMMENDED[kind])


@dataclass
class TrainOptions:
    dataset: str
    kind: str
    balance: bool = False
    specification: str = "prediction"  # prediction | detection | none
    group: bool = False
    epochs: int = 50
    enc1: int = 25
    enc2: int = 25
    context: bool = True    # feature di contesto temporale
    calibrate: bool = True  # calibra la regola di decisione sulla validazione
    split: str = "seizures"  # seizures | time (come l'originale)
    seq_len: int = SEQ_LEN  # LSTM: secondi di storia per ogni predizione (1 = come l'originale)
    # regolarizzazione e ottimizzazione (i default riproducono il training della versione precedente)
    weight_decay: float = 0.0      # AdamW: decadimento dei pesi
    schedule: str = "none"         # none | cosine (il learning rate scende fino a LR/20)
    patience: int = 0              # 0 = disattivato; altrimenti si ferma dopo N epoche senza miglioramenti in validazione
    noise: float = 0.0             # rumore gaussiano (in unita' di deviazione standard) sugli input di training
    seed: int | None = None        # per riprodurre un training


# --------------------------------------------------------------------------- #
# Preparazione degli input per ciascun tipo di rete
# --------------------------------------------------------------------------- #
def build_windows(x: np.ndarray, y: np.ndarray, size: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Finestre (feature x 29 istanti) con etichetta omogenea, come in ``train_NN.m``."""
    imgs, labels = [], []
    i, n = 0, len(y)
    while i + size <= n:
        count = int((y[i:i + size] == y[i]).sum())
        if count == size:
            imgs.append(x[i:i + size].T)
            labels.append(y[i])
        i += count
    if not imgs:
        raise ValueError("Nessuna finestra omogenea trovata: dataset troppo piccolo per la CNN")
    return np.stack(imgs)[:, None].astype(np.float32), np.asarray(labels, dtype=np.int64)


def causal_windows(z: torch.Tensor, idx: torch.Tensor, length: int, seg_start: torch.Tensor) -> torch.Tensor:
    """(B, length, F): per ogni indice t i ``length`` vettori fino a t compreso, senza uscire dal pezzo
    contiguo di t (all'inizio del pezzo si ripete il primo vettore)."""
    pos = idx[:, None] + torch.arange(-length + 1, 1)
    return z[torch.maximum(pos, seg_start[idx][:, None])]


def chunk_series(x, y, w=None, length: int = CHUNK):
    """Spezza una serie temporale in segmenti di lunghezza fissa (padding finale + maschera)."""
    n = len(x)
    b = -(-n // length)
    pad = b * length - n
    xp = np.pad(x, ((0, pad), (0, 0))).reshape(b, length, -1)
    yp = np.pad(y, (0, pad)).reshape(b, length)
    mask = np.pad(np.ones(n, dtype=np.float32), (0, pad)).reshape(b, length)
    wp = np.pad(np.ones(n, dtype=np.float32) if w is None else w, (0, pad)).reshape(b, length)
    return (torch.from_numpy(xp.astype(np.float32)), torch.from_numpy(yp),
            torch.from_numpy(wp.astype(np.float32)), torch.from_numpy(mask))


def class_weights(y: np.ndarray, specification: str) -> np.ndarray:
    """Penalizzazione dell'errore per classe (solo reti MSE), come nell'originale."""
    w = np.ones(N_CLASSES, dtype=np.float32)
    inter = max(int((y == INTERICTAL).sum()), 1)
    if specification == "prediction":
        pre = int((y == PREICTAL).sum())
        if pre:
            w[PREICTAL] = inter / pre * 2
    elif specification == "detection":
        ict = int((y == ICTAL).sum())
        if ict:
            w[ICTAL] = inter / ict * 18
    return w


def sample_weights(y: np.ndarray, specification: str) -> np.ndarray:
    return class_weights(y, specification)[y]


def balanced_ce_weights(y: np.ndarray) -> torch.Tensor:
    """Pesi per la cross-entropy: radice dell'inverso della frequenza (mitiga lo sbilanciamento)."""
    counts = np.maximum(np.bincount(y, minlength=N_CLASSES), 1).astype(np.float64)
    w = np.sqrt(counts.sum() / (N_CLASSES * counts))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def inverse_frequency(y: np.ndarray) -> np.ndarray:
    """Peso per classe = inverso della frequenza (media 1 sui campioni): bilanciamento senza togliere righe."""
    counts = np.maximum(np.bincount(y, minlength=N_CLASSES), 1).astype(np.float64)
    return (len(y) / (N_CLASSES * counts)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Ciclo di training generico
# --------------------------------------------------------------------------- #
def _batched_loss(model, loss_fn: Callable, tensors, batch_size: int = EVAL_BATCH) -> float:
    """Loss su tutto il set a blocchi (la LSTM con sequenze non sta in memoria tutta insieme)."""
    n = len(tensors[0])
    if n <= batch_size:
        return float(loss_fn(model, *tensors))
    total = 0.0
    for i in range(0, n, batch_size):
        part = [t[i:i + batch_size] for t in tensors]
        total += float(loss_fn(model, *part)) * len(part[0])
    return total / n


@dataclass
class Hyper:
    """Impostazioni di ottimizzazione di ``_fit`` (i default riproducono Adam a learning rate fisso)."""
    weight_decay: float = 0.0
    schedule: str = "none"
    patience: int = 0
    noise: float = 0.0
    clip: float = 0.0   # norma massima del gradiente (0 = nessun clipping)


def _fit(model, loss_fn: Callable, tensors, job: Job, *, epochs: int, lr: float,
         batch_size: int, val=None, params=None, hyper: Hyper = Hyper(), noisy: bool = True) -> None:
    """Adam(W) con early stopping sulla validazione. ``noisy``: il primo tensore sono feature a cui si puo'
    aggiungere rumore (falso per le reti che ricevono indici o sequenze)."""
    params = list(params if params is not None else model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=hyper.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr / 20)
             if hyper.schedule == "cosine" else None)
    n = len(tensors[0])
    best_state, best_val, best_epoch, stale = None, float("inf"), 0, 0
    for epoch in range(1, epochs + 1):
        job.check()
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            batch = [t[idx] for t in tensors]
            if hyper.noise > 0 and noisy:
                batch[0] = batch[0] + hyper.noise * torch.randn_like(batch[0])
            opt.zero_grad()
            loss = loss_fn(model, *batch)
            loss.backward()
            if hyper.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, hyper.clip)
            opt.step()
            total += loss.item() * len(idx)
        if sched is not None:
            sched.step()
        val_loss = None
        if val is not None:
            model.eval()
            with torch.no_grad():
                val_loss = _batched_loss(model, loss_fn, val)
            if val_loss < best_val:  # come MATLAB: si tiene la rete col miglior validation
                best_val, best_epoch, stale = val_loss, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        job.report(epoch, epochs, total / n, val_loss)
        if hyper.patience and val is not None and stale >= hyper.patience and epoch < epochs:
            job.stopped_early(epoch, best_epoch)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        job.set_best(best_epoch, best_val)


def _weighted_mse(model, x, y, w):
    target = F.one_hot(y, N_CLASSES).float()
    return (w * (model(x) - target).pow(2).mean(dim=1)).mean()


def _weighted_mse_seq(model, x, y, w, mask):
    target = F.one_hot(y, N_CLASSES).float()
    err = (model(x) - target).pow(2).mean(dim=-1)
    return (err * w * mask).sum() / mask.sum()


def _ce(weight: torch.Tensor):
    return lambda model, x, y: F.cross_entropy(model(x), y, weight=weight)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def uses_context(kind: str) -> bool:
    return kind not in NO_CONTEXT_KINDS


def train(job: Job, opts: TrainOptions) -> dict:
    kind = opts.kind
    if kind not in KINDS:
        raise ValueError(f"Rete sconosciuta: {kind}")
    if opts.schedule not in ("none", "cosine"):
        raise ValueError(f"Schedule sconosciuto: {opts.schedule}")
    if opts.seed is not None:
        torch.manual_seed(opts.seed)
        np.random.seed(opts.seed)
    hyper = Hyper(opts.weight_decay, opts.schedule, opts.patience, opts.noise,
                  clip=1.0 if kind in ("lstm", "delays") else 0.0)
    if kind == "autoencoder" and opts.enc2 > opts.enc1:
        raise ValueError("Number of features in the first encoder cannot be lower than in the second encoder")
    seq_len = opts.seq_len if kind == "lstm" else SEQ_LEN
    if seq_len < 1:
        raise ValueError("seq_len deve essere almeno 1")

    split = data.split_dataset(opts.dataset, opts.balance, opts.split)
    seg = split.piece_start()

    context = DEFAULT_CONTEXT if (opts.context and uses_context(kind)) else ()
    prep = Preprocessor.fit(split.x[:split.n_fit_block], context)
    z = prep(split.x, seg_start=seg)  # il contesto causale vede solo il passato del proprio pezzo
    n_in = prep.n_features
    xf, yf = z[split.fit_idx], split.y[split.fit_idx]
    xv, yv = z[split.val], split.y[split.val]

    model = build_model(kind, opts.enc1, opts.enc2, n_in)
    lr, bs, ep = LR[kind], BATCH[kind], opts.epochs
    has_val = len(yv) > 0

    if kind == "multilayer":
        job.start_stage("Training multilayer", 0, 1)
        cw = class_weights(yf, opts.specification)
        tr = (torch.from_numpy(xf), torch.from_numpy(yf), torch.from_numpy(cw[yf]))
        va = (torch.from_numpy(xv), torch.from_numpy(yv), torch.from_numpy(cw[yv])) if has_val else None
        _fit(model, _weighted_mse, tr, job, epochs=ep, lr=lr, batch_size=bs, val=va, hyper=hyper)

    elif kind == "delays":
        job.start_stage("Training network with delays", 0, 1)
        # rete ricorrente: serve una serie contigua. Il bilanciamento non toglie righe (creerebbe salti
        # temporali artificiali) ma pesa le classi con l'inverso della frequenza.
        xd, yd = z[:split.n_fit_block], split.y[:split.n_fit_block]
        cw = class_weights(yd, opts.specification)
        if opts.balance:
            cw = cw * inverse_frequency(yd)
        va = chunk_series(xv, yv, cw[yv]) if has_val else None
        chunks = chunk_series(xd, yd, cw[yd])
        # il ciclo Python sui 256 passi e' il collo di bottiglia: sui dataset grandi (es. "all") si
        # allarga il batch per restare sotto ~MAX_DELAY_STEPS aggiornamenti per epoca
        bs = max(bs, -(-len(chunks[0]) // MAX_DELAY_STEPS))
        _fit(model, _weighted_mse_seq, chunks, job, epochs=ep, lr=lr, batch_size=bs, val=va, hyper=hyper)

    elif kind == "cnn":
        job.start_stage("Training CNN", 0, 1)
        imgs, labels = build_windows(xf, yf)
        va = None
        if has_val:
            try:
                vi, vl = build_windows(xv, yv)
                va = (torch.from_numpy(vi), torch.from_numpy(vl))
            except ValueError:
                va = None  # validazione troppo corta per una finestra
        _fit(model, _ce(balanced_ce_weights(labels)), (torch.from_numpy(imgs), torch.from_numpy(labels)),
             job, epochs=ep, lr=lr, batch_size=bs, val=va, hyper=hyper)

    elif kind == "lstm":
        job.start_stage("Training LSTM", 0, 1)
        cw = balanced_ce_weights(yf)
        ce = _ce(cw)
        if seq_len == 1:
            seq = lambda a: torch.from_numpy(a).unsqueeze(1)  # noqa: E731
            va = (seq(xv), torch.from_numpy(yv)) if has_val else None
            _fit(model, ce, (seq(xf), torch.from_numpy(yf)), job, epochs=ep, lr=lr, batch_size=bs, val=va, hyper=hyper)
        else:
            # sequenze vere: gli ultimi seq_len secondi, presi dalla serie contigua (anche col bilanciamento)
            zt, st = torch.from_numpy(z), torch.from_numpy(seg)
            loss = lambda m, i, y: F.cross_entropy(m(causal_windows(zt, i, seq_len, st)), y, weight=cw)  # noqa: E731
            vidx = torch.arange(split.n_fit_block, split.n_train)
            va = (vidx, torch.from_numpy(yv)) if has_val else None
            _fit(model, loss, (torch.from_numpy(split.fit_idx), torch.from_numpy(yf)), job,
                 epochs=ep, lr=lr, batch_size=bs, val=va, hyper=hyper, noisy=False)

    else:  # autoencoder: 2 autoencoder sparsi in cascata + softmax + fine tuning
        assert isinstance(model, StackedAutoencoder)
        tx, ty = torch.from_numpy(xf), torch.from_numpy(yf)
        ce = _ce(balanced_ce_weights(yf))
        job.start_stage("Autoencoder 1", 0, 4)
        _fit(model.ae1, lambda m, b: m.loss(b), (tx,), job, epochs=ep, lr=lr, batch_size=bs)
        with torch.no_grad():
            f1 = model.ae1.encode(tx)
        job.start_stage("Autoencoder 2", 1, 4)
        _fit(model.ae2, lambda m, b: m.loss(b), (f1,), job, epochs=ep, lr=lr, batch_size=bs)
        with torch.no_grad():
            f2 = model.ae2.encode(f1)
            fv = None
            if has_val:
                fv = model.ae2.encode(model.ae1.encode(torch.from_numpy(xv)))
        job.start_stage("Softmax layer", 2, 4)
        _fit(model.softmax, ce, (f2, ty), job, epochs=ep, lr=lr, batch_size=bs,
             val=(fv, torch.from_numpy(yv)) if has_val else None, hyper=hyper, noisy=False)
        job.start_stage("Fine tuning", 3, 4)
        _fit(model, ce, (tx, ty), job, epochs=ep, lr=lr / 5, batch_size=bs,
             val=(torch.from_numpy(xv), torch.from_numpy(yv)) if has_val else None, hyper=hyper)

    job.check()

    decision = Decision()
    val_scores = val_seg = None
    if has_val:
        val_scores = scores_at(kind, model, z, seg, np.arange(split.n_fit_block, split.n_train), seq_len)
        val_seg = seg[split.val] - split.n_fit_block
        if opts.calibrate:
            decision = fit_decision(kind, val_scores, yv, val_seg)

    meta = {
        "dataset": opts.dataset, "kind": kind, "balance": opts.balance,
        "specification": opts.specification if kind in MSE_KINDS else "none",
        "epochs": ep, "enc1": opts.enc1, "enc2": opts.enc2,
        "context": [list(op) for op in context], "calibrated": decision.calibrated,
        "weight_decay": opts.weight_decay, "schedule": opts.schedule, "patience": opts.patience,
        "noise": opts.noise, "seed": opts.seed,
        "bias": [round(float(b), 4) for b in decision.bias],
        "decision": decision.to_dict(), "split": opts.split, "seq_len": seq_len,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    # prima la valutazione: se fallisce non si salva (e non si archivia) niente
    result = evaluate(kind, model, prep, decision, split, opts.group, seq_len)
    result["training"] = training_summary(job, ep)
    if has_val:
        evidence = decision.evidence(kind, val_scores, val_seg)
        result["validation"] = {
            "n": int(len(yv)), "support": {n: int((yv == i).sum()) for i, n in enumerate(data.CLASS_NAMES)},
            "preictal_auc": auc_score(evidence[:, PREICTAL], yv == PREICTAL),
            "ictal_auc": auc_score(evidence[:, ICTAL], yv == ICTAL)}
        if opts.calibrate:
            result["warnings"] += [
                _warning("val_class_missing", f"La validazione non contiene punti {name}: "
                         f"la soglia {name} non e' stata calibrata (resta 0,5).")
                for c, name in ((PREICTAL, "pre-ictali"), (ICTAL, "ictali")) if not (yv == c).any()]
    else:
        result["warnings"].append(_warning(
            "no_validation", "Nessuna validazione: niente early stopping ne' calibrazione delle soglie."))
    meta["version"] = save_model(opts.dataset, kind, model, prep, decision, meta)
    result["meta"] = meta
    return result


def training_summary(job: Job, epochs: int) -> dict:
    """Come e' andato l'ultimo stage di training: epoche eseguite, epoca della rete tenuta, early stopping."""
    run = [h["epoch"] for h in job.history if h["stage"] == job.stage]
    best = job.best.get(job.stage)
    return {"stage": job.stage, "epochs_requested": epochs, "epochs_run": max(run) if run else 0,
            "best_epoch": best["epoch"] if best else None,
            "early_stopped": any(e["stage"] == job.stage for e in job.early_stops)}


def _warning(code: str, message: str) -> dict:
    """Avviso per l'utente: ``code`` stabile (il frontend puo' tradurlo), ``message`` in italiano."""
    return {"code": code, "message": message}


# --------------------------------------------------------------------------- #
# Regola di decisione
# --------------------------------------------------------------------------- #
@dataclass
class Decision:
    """Da punteggi della rete a classi.

    * ``thresholds`` None: argmax dei punteggi + ``bias`` (reti salvate prima di questa versione, o
      calibrazione disattivata con bias nulli).
    * altrimenti: probabilita' per classe smussate con una media causale su ``smooth`` secondi; ictale se
      supera la sua soglia, altrimenti pre-ictale se supera la sua, altrimenti interictale.
    """
    thresholds: dict[int, float] | None = None
    smooth: dict[int, int] = field(default_factory=lambda: {PREICTAL: 1, ICTAL: 1})
    bias: np.ndarray = field(default_factory=lambda: np.zeros(N_CLASSES, dtype=np.float32))

    @property
    def calibrated(self) -> bool:
        return self.thresholds is not None or bool(np.any(self.bias))

    def evidence(self, kind: str, scores: np.ndarray, seg_start: np.ndarray | None = None) -> np.ndarray:
        """Punteggi su cui si applica la regola (e si calcola l'AUC)."""
        if self.thresholds is None:
            return scores
        prob = scores if kind in MSE_KINDS else np.exp(scores)
        out = prob.astype(np.float32, copy=True)
        for c in (PREICTAL, ICTAL):
            if self.smooth[c] > 1:
                out[:, c] = causal_mean(prob[:, c], self.smooth[c], seg_start)
        return out

    def predict(self, evidence: np.ndarray) -> np.ndarray:
        if self.thresholds is None:
            return (evidence + self.bias).argmax(axis=1)
        pred = np.full(len(evidence), INTERICTAL, dtype=np.int64)
        pred[evidence[:, PREICTAL] >= self.thresholds[PREICTAL]] = PREICTAL
        pred[evidence[:, ICTAL] >= self.thresholds[ICTAL]] = ICTAL
        return pred

    def to_dict(self) -> dict:
        d: dict = {"rule": "argmax", "bias": [float(b) for b in self.bias]}
        if self.thresholds is not None:
            d = {"rule": "thresholds",
                 "thresholds": {"preictal": float(self.thresholds[PREICTAL]), "ictal": float(self.thresholds[ICTAL])},
                 "smooth_s": {"preictal": int(self.smooth[PREICTAL]), "ictal": int(self.smooth[ICTAL])},
                 "bias": [0.0] * N_CLASSES}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Decision":
        if d.get("rule") == "thresholds":
            t, s = d["thresholds"], d["smooth_s"]
            return cls({PREICTAL: t["preictal"], ICTAL: t["ictal"]}, {PREICTAL: s["preictal"], ICTAL: s["ictal"]})
        return cls(bias=np.asarray(d.get("bias", [0.0] * N_CLASSES), dtype=np.float32))


def best_threshold(score: np.ndarray, positive: np.ndarray, n_candidates: int = 256) -> tuple[float, float]:
    """Soglia che massimizza la balanced accuracy (sens + spec) / 2 di ``score >= soglia``; restituisce
    (soglia, balanced accuracy)."""
    pos, neg = np.sort(score[positive]), np.sort(score[~positive])
    cand = np.unique(np.quantile(score, np.linspace(0, 1, n_candidates)))
    sens = 1 - np.searchsorted(pos, cand, side="left") / len(pos)
    spec = np.searchsorted(neg, cand, side="left") / len(neg)
    ba = (sens + spec) / 2
    i = int(np.argmax(ba))
    return float(cand[i]), float(ba[i])


def fit_decision(kind: str, scores: np.ndarray, truth: np.ndarray, seg_start: np.ndarray | None = None,
                 grid: tuple[int, ...] = SMOOTH_GRID) -> Decision:
    """Per ciascuna classe (pre-ictale, ictale) sceglie sulla validazione la finestra di smoothing e la
    soglia con la miglior balanced accuracy uno-contro-tutti. A parita' si preferisce la finestra piu'
    corta (meno ritardo). Una classe assente dalla validazione tiene soglia 0,5 e nessuno smoothing."""
    prob = scores if kind in MSE_KINDS else np.exp(scores)
    thresholds, smooth = {PREICTAL: 0.5, ICTAL: 0.5}, {PREICTAL: 1, ICTAL: 1}
    for c in (PREICTAL, ICTAL):
        positive = truth == c
        if not positive.any() or positive.all():
            continue
        best = -1.0
        for w in grid:
            ev = causal_mean(prob[:, c], w, seg_start) if w > 1 else prob[:, c]
            t, ba = best_threshold(ev, positive)
            if ba > best + 1e-4:
                best, thresholds[c], smooth[c] = ba, t, w
    return Decision(thresholds, smooth)


def calibrate(scores: np.ndarray, truth: np.ndarray, specification: str,
              steps: int = 31, span: float = 3.0) -> np.ndarray:
    """Regola della versione precedente (resta per confronto): offset additivi sui punteggi pre-ictale e
    ictale che massimizzano la balanced accuracy sulla validazione, poi argmax."""
    bias = np.zeros(N_CLASSES, dtype=np.float32)
    present = [c for c in (PREICTAL, ICTAL) if (truth == c).any() and (truth != c).any()]
    if not present:
        return bias
    weight = {"prediction": {PREICTAL: 0.75, ICTAL: 0.25},
              "detection": {PREICTAL: 0.25, ICTAL: 0.75}}.get(specification, {PREICTAL: 0.5, ICTAL: 0.5})
    scale = np.maximum(scores.std(axis=0), 1e-6)
    grids = {c: (np.linspace(-span, span, steps) * scale[c] if c in present else np.zeros(1))
             for c in (PREICTAL, ICTAL)}
    total = sum(weight[c] for c in present)

    def balanced(pred: np.ndarray, c: int) -> float:
        p, t = pred == c, truth == c
        return 0.5 * (p[t].mean() + (~p)[~t].mean())

    best, best_score = bias, -np.inf
    shifted = scores.copy()
    for b1 in grids[PREICTAL]:
        for b2 in grids[ICTAL]:
            shifted[:, PREICTAL] = scores[:, PREICTAL] + b1
            shifted[:, ICTAL] = scores[:, ICTAL] + b2
            pred = shifted.argmax(axis=1)
            obj = sum(weight[c] * balanced(pred, c) for c in present) / total
            obj -= 0.002 * (abs(b1) / scale[PREICTAL] + abs(b2) / scale[ICTAL]) / span
            if obj > best_score:
                best_score, best = obj, np.array([0.0, b1, b2], dtype=np.float32)
    return best


# --------------------------------------------------------------------------- #
# Salvataggio / caricamento
# --------------------------------------------------------------------------- #
def model_path(dataset: str, kind: str):
    """File della versione corrente (le precedenti sono in ``<dataset>/.versions/<rete>/``, vedi ``versions.py``)."""
    return versions.current_path(dataset, kind)


def save_model(dataset: str, kind: str, model, prep: Preprocessor, decision: Decision, meta: dict) -> str:
    """Salva la rete come versione corrente (archiviando la precedente) e restituisce la sua versione."""
    return versions.write_current(dataset, kind, {
        "state": model.state_dict(), "prep": prep.to_dict(), "bias": [float(b) for b in decision.bias],
        "decision": decision.to_dict(), "meta": meta})


def _resolve(dataset: str, kind: str, version: str | None) -> versions.VersionRef:
    ref = versions.resolve(dataset, kind, version)
    if ref is None:
        if version is None:
            raise FileNotFoundError(
                f"Nessuna rete '{kind}' salvata per il dataset '{dataset}': addestrala prima.")
        raise FileNotFoundError(f"Nessuna versione '{version}' della rete '{kind}' per il dataset '{dataset}'")
    return ref


def load_model(dataset: str, kind: str, version: str | None = None):
    """(rete, preprocessing, regola di decisione, metadati) di una rete salvata (``None`` = la corrente)."""
    ref = _resolve(dataset, kind, version)
    ckpt = versions.load_checkpoint(versions.read_bytes(ref.path))
    meta = dict(ckpt["meta"])
    meta["version"] = ref.version  # le reti vecchie non l'hanno scritta nel file
    if "prep" in ckpt:
        prep = Preprocessor.from_dict(ckpt["prep"])
    else:  # rete salvata dalla versione precedente (normalizzazione min-max, nessuna calibrazione)
        prep = Scaler.from_dict(ckpt["scaler"])
    n_in = prep.n_features if uses_context(kind) else prep.n_base
    model = build_model(kind, meta.get("enc1", 25), meta.get("enc2", 25), n_in)
    model.load_state_dict(ckpt["state"])
    if "decision" in ckpt:
        decision = Decision.from_dict(ckpt["decision"])
    else:
        decision = Decision(bias=np.asarray(ckpt.get("bias", [0.0] * N_CLASSES), dtype=np.float32))
    return model, prep, decision, meta


LOSS_NAME = {"multilayer": "weighted mean squared error", "delays": "weighted mean squared error"}


def describe_architecture(kind: str, enc1: int = 25, enc2: int = 25, context: bool = True, seq_len: int = SEQ_LEN) -> dict:
    """Architettura di una rete con le impostazioni date, senza addestrarla: strati, parametri, ingressi e
    come viene addestrata. Stessa forma di ``describe_model`` cosi' la UI usa lo stesso disegno."""
    if kind not in KINDS:
        raise ValueError(f"Rete sconosciuta: {kind}")
    if kind == "autoencoder" and enc2 > enc1:
        raise ValueError("Number of features in the first encoder cannot be lower than in the second encoder")
    ops = DEFAULT_CONTEXT if (context and uses_context(kind)) else ()
    n_in = data.N_FEATURES * (1 + len(ops))
    seq = seq_len if kind == "lstm" else SEQ_LEN
    model = build_model(kind, enc1, enc2, n_in)
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    return {
        "network": kind, "architecture": ARCHITECTURE[kind].format(n=n_in, seq=seq, e1=enc1, e2=enc2),
        "parameters": sum(int(np.prod(s)) for s in shapes.values()), "inputs": n_in, "base_features": data.N_FEATURES,
        "context": [list(op) for op in ops], "seq_len": seq, "layers": layer_specs(kind, shapes, n_in, seq),
        "loss": LOSS_NAME.get(kind, "cross-entropy"), "learning_rate": LR[kind], "batch_size": BATCH[kind],
        "optimizer": "Adam", "recommended": recommended(kind),
    }


def saved_models(dataset: str) -> dict[str, dict | None]:
    out: dict[str, dict | None] = {}
    for kind in KINDS:
        path = model_path(dataset, kind)
        out[kind] = versions.describe_file(path)["meta"] if path.exists() else None
    return out


def describe_model(dataset: str, kind: str, version: str | None = None) -> dict | None:
    """Caratteristiche di una versione salvata (``None`` = la corrente): versione, etichetta e note,
    architettura, strati, parametri, input e impostazioni di training. ``None`` se non esiste."""
    ref = versions.resolve(dataset, kind, version)
    if ref is None:
        return None
    info = versions.describe_file(ref.path)  # in cache per (file, mtime)
    meta = info["meta"]
    meta["version"] = ref.version
    n_base = info["n_base"]
    n_in = n_base * (1 + len(meta.get("context", []))) if uses_context(kind) else n_base
    seq = meta.get("seq_len", SEQ_LEN)
    try:
        layers = layer_specs(kind, info["shapes"], n_in, seq)
    except ValueError:
        log.exception("Strati non ricavabili: %s/%s/%s", dataset, kind, ref.version)
        layers = None
    return {
        "dataset": dataset, "network": kind, "version": ref.version, "current": ref.current,
        **versions.read_sidecar(dataset, kind, ref.version), "meta": meta,
        "architecture": ARCHITECTURE[kind].format(n=n_in, seq=seq, e1=meta.get("enc1", 25), e2=meta.get("enc2", 25)),
        "parameters": info["params"], "inputs": n_in, "base_features": n_base,
        "file_kb": info["file_kb"], "legacy": info["legacy"], "layers": layers,
    }


def delete_model(dataset: str, kind: str) -> bool:
    """Cancella la versione corrente (la piu' recente tra le archiviate, se ci sono, diventa la corrente)."""
    ref = versions.resolve(dataset, kind)
    return ref is not None and versions.delete_version(dataset, kind, ref.version) is not None


def saved_datasets() -> list[str]:
    """Dataset con almeno una rete salvata (anche se il .mat non c'e' piu')."""
    if not MODELS_DIR.exists():
        return []
    return sorted(p.name for p in MODELS_DIR.iterdir()
                  if p.is_dir() and data.valid_id(p.name) and any((p / f"{k}.pt").exists() for k in KINDS))


def test_saved(dataset: str, kind: str, balance: bool, group: bool, version: str | None = None,
               model_dataset: str | None = None) -> dict:
    """Testa una rete salvata (``None`` = l'ultima) sullo stesso split con cui e' stata addestrata (le reti vecchie: ``time``).

    ``model_dataset``: dataset su cui la rete e' stata addestrata, se diverso da ``dataset``. In quel caso il test
    usa l'intera registrazione di ``dataset`` (nessuna parte e' stata vista in training), vedi ``data.foreign_split``.
    """
    source = model_dataset or dataset
    model, prep, decision, meta = load_model(source, kind, version)
    seq_len = meta.get("seq_len", SEQ_LEN)
    if source == dataset:
        split = data.split_dataset(dataset, balance, meta.get("split", "time"))
        result = evaluate(kind, model, prep, decision, split, group, seq_len)
    else:
        result = evaluate(kind, model, prep, decision, data.foreign_split(dataset, source), group, seq_len)
        result["cross_dataset"] = {"model_dataset": source, "test_dataset": dataset, "scope": "full_recording"}
    result["meta"] = meta
    return result


# --------------------------------------------------------------------------- #
# Punteggi, test e metriche
# --------------------------------------------------------------------------- #
def scores_at(kind: str, model, z: np.ndarray, seg_start: np.ndarray | None, positions: np.ndarray,
              seq_len: int = SEQ_LEN) -> np.ndarray:
    """Punteggi per classe (N,3), uno per secondo, nelle posizioni (contigue) ``positions`` della serie ``z``.

    Reti MSE: uscite lineari. Reti con cross-entropy: log-probabilita'. CNN e LSTM con sequenze leggono la
    finestra causale che termina in ogni posizione.
    """
    model.eval()
    positions = np.asarray(positions, dtype=np.int64)
    seg = torch.from_numpy(np.zeros(len(z), dtype=np.int64) if seg_start is None else seg_start)
    zt = torch.from_numpy(z)
    out = []
    with torch.no_grad():
        if kind == "delays":
            xc, *_ = chunk_series(z[positions], np.zeros(len(positions), dtype=np.int64))
            return model(xc).reshape(-1, N_CLASSES)[:len(positions)].numpy()
        for i in range(0, len(positions), EVAL_BATCH):
            idx = torch.from_numpy(positions[i:i + EVAL_BATCH])
            if kind == "cnn":
                o = model(causal_windows(zt, idx, WINDOW, seg).transpose(1, 2).unsqueeze(1))
            elif kind == "lstm":
                o = model(causal_windows(zt, idx, seq_len, seg) if seq_len > 1 else zt[idx].unsqueeze(1))
            else:
                o = model(zt[idx])
            out.append(o if kind in MSE_KINDS else F.log_softmax(o, dim=1))
    return torch.cat(out).numpy() if out else np.zeros((0, N_CLASSES), dtype=np.float32)


def split_scores(kind: str, model, prep, split: Split, part: str = "test",
                 seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    """Punteggi e classi vere del blocco ``val`` o ``test`` di uno split."""
    seg = split.piece_start()
    z = prep(split.x, context=uses_context(kind), seg_start=seg)
    sl = split.val if part == "val" else split.test
    return scores_at(kind, model, z, seg, np.arange(sl.start, sl.stop), seq_len), split.y[sl]


def predict_scores(kind: str, model, x: np.ndarray, y: np.ndarray, seq_len: int = SEQ_LEN):
    """Punteggi per una serie contigua gia' preprocessata e classi vere allineate."""
    return scores_at(kind, model, x, None, np.arange(len(x)), seq_len), y


def group_filter(pred: np.ndarray, window: int = 10, min_equal: int = 9) -> np.ndarray:
    """Modalita' "Group": un punto resta valido solo se almeno 9 dei 10 punti
    consecutivi coincidono, altrimenti viene riportato a interictale."""
    out = pred.copy()
    m = len(pred) - window
    if m <= 0:
        return out
    count = np.ones(m, dtype=np.int64)
    for j in range(1, window):
        count += pred[:m] == pred[j:j + m]
    out[:m][count < min_equal] = INTERICTAL
    return out


def _rising_edges(mask: np.ndarray) -> int:
    return int((np.diff(mask.astype(np.int8)) == 1).sum())


def _runs(mask: np.ndarray) -> np.ndarray:
    """(inizio, fine esclusa) di ogni tratto consecutivo a True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], axis=1)


def _alarms(mask: np.ndarray, merge_gap: int) -> np.ndarray:
    """Allarmi = tratti di predizione positiva; quelli separati da meno di ``merge_gap`` s si fondono."""
    runs = _runs(mask)
    if len(runs) == 0:
        return runs
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] < merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return np.asarray(merged)


def event_metrics(pred: np.ndarray, true: np.ndarray, merge_gap: int = MERGE_GAP_S) -> dict:
    """Metriche per crisi, come si valuta un sistema di allerta (1 punto = 1 secondo).

    * prediction: una crisi e' prevista se nel suo pre-ictale (fino a 15 min prima) c'e' almeno un punto
      predetto pre-ictale; anticipo = secondi fra il primo e l'inizio della crisi;
    * detection: una crisi e' rilevata se durante la crisi c'e' almeno un punto predetto ictale;
      latenza = secondi dall'inizio della crisi;
    * falsi allarmi: allarmi (tratti fusi se distanti < ``merge_gap`` s) che non toccano nessun punto della
      classe vera corrispondente (per la prediction vale anche la crisi stessa), per ora di interictale.
    """
    seizures = _runs(true == ICTAL)
    inter_h = float((true == INTERICTAL).sum()) / 3600
    pre_n = pre_hit = 0
    anticipation, latency = [], []
    det_hit = 0
    for s, e in seizures:
        p = s
        while p > 0 and true[p - 1] == PREICTAL:
            p -= 1
        if p < s:
            pre_n += 1
            hits = np.flatnonzero(pred[p:s] == PREICTAL)
            if len(hits):
                pre_hit += 1
                anticipation.append(float(s - (p + hits[0])))
        hits = np.flatnonzero(pred[s:e] == ICTAL)
        if len(hits):
            det_hit += 1
            latency.append(float(hits[0]))

    def false_alarms(cls: int, ok: np.ndarray) -> int:
        return int(sum(1 for s, e in _alarms(pred == cls, merge_gap) if not ok[s:e].any()))

    fa_pre = false_alarms(PREICTAL, (true == PREICTAL) | (true == ICTAL))
    fa_ict = false_alarms(ICTAL, true == ICTAL)
    per_h = lambda k: k / inter_h if inter_h > 0 else None  # noqa: E731
    return {
        "interictal_hours": round(inter_h, 2),
        "preictal": {"seizures": pre_n, "predicted": pre_hit, "sensitivity": _ratio(pre_hit, pre_n),
                     "false_alarms": fa_pre, "fa_per_hour": per_h(fa_pre),
                     "mean_anticipation_s": float(np.mean(anticipation)) if anticipation else None},
        "ictal": {"seizures": int(len(seizures)), "detected": det_hit, "sensitivity": _ratio(det_hit, len(seizures)),
                  "false_alarms": fa_ict, "fa_per_hour": per_h(fa_ict),
                  "mean_latency_s": float(np.mean(latency)) if latency else None},
    }


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def auc_score(score: np.ndarray, positive: np.ndarray) -> float | None:
    """Area sotto la curva ROC (Mann-Whitney); None se manca una delle due classi."""
    n1 = int(positive.sum())
    n0 = len(positive) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def class_metrics(pred: np.ndarray, true: np.ndarray, cls: int, score: np.ndarray | None = None) -> dict:
    p, t = pred == cls, true == cls
    tp, tn = int((p & t).sum()), int((~p & ~t).sum())
    fp, fn = int((p & ~t).sum()), int((~p & t).sum())
    out = {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
           "sensitivity": _ratio(tp, tp + fn), "specificity": _ratio(tn, tn + fp)}
    if score is not None:
        out["auc"] = auc_score(score, t)
    return out


def build_timeline(pred: np.ndarray, true: np.ndarray, kind: str, max_bins: int = 300,
                   evidence: np.ndarray | None = None) -> dict:
    """Serie vero/predetto ridotte a ~300 celle; per ogni cella vale la classe piu'
    grave (ictale > pre-ictale > interictale), cosi' gli eventi brevi restano visibili.
    Tutte le reti, CNN compresa, producono una predizione al secondo."""
    n = len(true)
    size = max(1, -(-n // max_bins))
    bins = -(-n // size)
    pad = bins * size - n

    def reduce(a: np.ndarray) -> list[int]:
        return np.pad(a, (0, pad)).reshape(bins, size).max(axis=1).astype(int).tolist()

    out = {"bins": bins, "points_per_bin": size, "unit": "second",
           "true": reduce(true), "pred": reduce(pred)}
    if evidence is not None:
        # punteggio su cui la regola decide (probabilita' smussata), massimo per cella: mostra perche' scatta un allarme
        out["evidence"] = {
            name: np.round(np.pad(evidence[:, c], (0, pad)).reshape(bins, size).max(axis=1), 3).tolist()
            for c, name in ((PREICTAL, "preictal"), (ICTAL, "ictal"))}
    return out


def evaluate(kind: str, model, prep, decision: Decision | np.ndarray, split: Split, group: bool,
             seq_len: int = SEQ_LEN) -> dict:
    if not isinstance(decision, Decision):  # bias della versione precedente
        decision = Decision(bias=np.asarray(decision, dtype=np.float32))
    scores, true = split_scores(kind, model, prep, split, "test", seq_len)
    seg_test = split.piece_start()[split.test] - split.n_train
    evidence = decision.evidence(kind, scores, seg_test)
    pred = decision.predict(evidence)
    if group:
        pred = group_filter(pred)
    result = {
        "preictal": class_metrics(pred, true, PREICTAL, evidence[:, PREICTAL]),
        "ictal": class_metrics(pred, true, ICTAL, evidence[:, ICTAL]),
        "interictal": class_metrics(pred, true, INTERICTAL, evidence[:, INTERICTAL]),
        "events": event_metrics(pred, true),
        "n_test": int(len(true)),
        "support": {n: int((true == i).sum()) for i, n in enumerate(data.CLASS_NAMES)},
        "group": group,
        "decision": decision.to_dict(),
        "timeline": build_timeline(pred, true, kind, evidence=evidence),
    }
    if group:
        result["alarms"] = {"preictal": _rising_edges(pred == PREICTAL),
                            "ictal": _rising_edges(pred == ICTAL)}
    result["warnings"] = result_warnings(result)
    return result


FEW_SEIZURES = 5      # sotto questo numero di crisi nel test le metriche per evento sono molto instabili


def result_warnings(result: dict) -> list[dict]:
    """Avvisi per leggere correttamente un risultato (il frontend segnala da solo gli AUC vicini al caso)."""
    out = []
    n = result["events"]["ictal"]["seizures"]
    if n < FEW_SEIZURES:
        out.append(_warning("few_seizures", f"Nel test ci sono solo {n} crisi: le metriche per evento "
                            "(crisi previste/rilevate, falsi allarmi) sono molto instabili."))
    return out
