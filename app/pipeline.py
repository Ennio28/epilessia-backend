"""Training, salvataggio, test e metriche (porting di ``train_NN.m`` e ``test_NN.m``).

Rispetto all'originale MATLAB:
* preprocessing robusto (arcsinh + z-score) e feature di contesto causali (``features.py``);
* blocco di validazione cronologico per l'early stopping (si tiene la rete col miglior val loss);
* calibrazione della soglia di decisione sulla validazione (offset additivi sui punteggi);
* AUC, indipendente dalla soglia, accanto a sensibilita' e specificita'.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from . import data
from .config import MODELS_DIR
from .data import ICTAL, INTERICTAL, PREICTAL, Scaler, Split
from .features import Preprocessor
from .jobs import Job
from .models import CHUNK, KINDS, N_CLASSES, SEQ_LEN, WINDOW, StackedAutoencoder, build_model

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
    calibrate: bool = True  # calibra la soglia sulla validazione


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


# --------------------------------------------------------------------------- #
# Ciclo di training generico
# --------------------------------------------------------------------------- #
def _fit(model, loss_fn: Callable, tensors, job: Job, *, epochs: int, lr: float,
         batch_size: int, val=None, params=None) -> None:
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr)
    n = len(tensors[0])
    best_state, best_val = None, float("inf")
    for epoch in range(1, epochs + 1):
        job.check()
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model, *[t[idx] for t in tensors])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_loss = None
        if val is not None:
            model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(model, *val))
            if val_loss < best_val:  # come MATLAB: si tiene la rete col miglior validation
                best_val = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        job.report(epoch, epochs, total / n, val_loss)
    if best_state is not None:
        model.load_state_dict(best_state)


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
    if kind == "autoencoder" and opts.enc2 > opts.enc1:
        raise ValueError("Number of features in the first encoder cannot be lower than in the second encoder")

    feats, trg = data.load_dataset(opts.dataset)
    split = data.make_split(feats, trg, opts.balance)

    context = DEFAULT_CONTEXT if (opts.context and uses_context(kind)) else ()
    prep = Preprocessor.fit(split.x[:split.n_fit_block], context)
    z = prep(split.x)  # intera serie contigua: il contesto causale vede solo il passato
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
        _fit(model, _weighted_mse, tr, job, epochs=ep, lr=lr, batch_size=bs, val=va)

    elif kind == "delays":
        job.start_stage("Training network with delays", 0, 1)
        cw = class_weights(yf, opts.specification)
        va = chunk_series(xv, yv, cw[yv]) if has_val else None
        _fit(model, _weighted_mse_seq, chunk_series(xf, yf, cw[yf]), job, epochs=ep, lr=lr,
             batch_size=bs, val=va)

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
             job, epochs=ep, lr=lr, batch_size=bs, val=va)

    elif kind == "lstm":
        job.start_stage("Training LSTM", 0, 1)
        seq = lambda a: torch.from_numpy(a).unsqueeze(1).repeat(1, SEQ_LEN, 1)  # noqa: E731
        va = (seq(xv), torch.from_numpy(yv)) if has_val else None
        _fit(model, _ce(balanced_ce_weights(yf)), (seq(xf), torch.from_numpy(yf)), job,
             epochs=ep, lr=lr, batch_size=bs, val=va)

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
             val=(fv, torch.from_numpy(yv)) if has_val else None)
        job.start_stage("Fine tuning", 3, 4)
        _fit(model, ce, (tx, ty), job, epochs=ep, lr=lr / 5, batch_size=bs,
             val=(torch.from_numpy(xv), torch.from_numpy(yv)) if has_val else None)

    job.check()

    bias = np.zeros(N_CLASSES, dtype=np.float32)
    if opts.calibrate and has_val:
        scores, truth = predict_scores(kind, model, z[split.val], split.y[split.val])
        bias = calibrate(scores, truth, opts.specification)

    meta = {
        "dataset": opts.dataset, "kind": kind, "balance": opts.balance,
        "specification": opts.specification if kind in MSE_KINDS else "none",
        "epochs": ep, "enc1": opts.enc1, "enc2": opts.enc2,
        "context": [list(op) for op in context], "calibrated": bool(opts.calibrate and has_val),
        "bias": [round(float(b), 4) for b in bias],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_model(opts.dataset, kind, model, prep, bias, meta)
    result = evaluate(kind, model, prep, bias, split, opts.group)
    result["meta"] = meta
    return result


# --------------------------------------------------------------------------- #
# Salvataggio / caricamento
# --------------------------------------------------------------------------- #
def model_path(dataset: str, kind: str):
    if not data.valid_id(dataset) or kind not in KINDS:
        raise ValueError("Dataset o rete non valida")
    return MODELS_DIR / dataset / f"{kind}.pt"


def save_model(dataset: str, kind: str, model, prep: Preprocessor, bias: np.ndarray, meta: dict) -> None:
    path = model_path(dataset, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "prep": prep.to_dict(), "bias": [float(b) for b in bias],
                "meta": meta}, path)


def load_model(dataset: str, kind: str):
    path = model_path(dataset, kind)
    if not path.exists():
        raise FileNotFoundError(
            f"Nessuna rete '{kind}' salvata per il dataset '{dataset}': addestrala prima.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    meta = ckpt["meta"]
    if "prep" in ckpt:
        prep = Preprocessor.from_dict(ckpt["prep"])
    else:  # rete salvata dalla versione precedente (normalizzazione min-max, nessuna calibrazione)
        prep = Scaler.from_dict(ckpt["scaler"])
    n_in = prep.n_features if uses_context(kind) else prep.n_base
    model = build_model(kind, meta.get("enc1", 25), meta.get("enc2", 25), n_in)
    model.load_state_dict(ckpt["state"])
    bias = np.asarray(ckpt.get("bias", [0.0] * N_CLASSES), dtype=np.float32)
    return model, prep, bias, meta


def saved_models(dataset: str) -> dict[str, dict | None]:
    out: dict[str, dict | None] = {}
    for kind in KINDS:
        path = model_path(dataset, kind)
        if path.exists():
            out[kind] = torch.load(path, map_location="cpu", weights_only=True)["meta"]
        else:
            out[kind] = None
    return out


def test_saved(dataset: str, kind: str, balance: bool, group: bool) -> dict:
    model, prep, bias, meta = load_model(dataset, kind)
    feats, trg = data.load_dataset(dataset)
    result = evaluate(kind, model, prep, bias, data.make_split(feats, trg, balance), group)
    result["meta"] = meta
    return result


# --------------------------------------------------------------------------- #
# Punteggi, calibrazione, test e metriche
# --------------------------------------------------------------------------- #
def predict_scores(kind: str, model, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Punteggi per classe (N,3) e classi vere allineate (la CNN lavora per finestre).

    Reti MSE: uscite lineari. Reti con cross-entropy: log-probabilita'.
    """
    model.eval()
    with torch.no_grad():
        if kind == "cnn":
            imgs, labels = build_windows(x, y)
            return F.log_softmax(model(torch.from_numpy(imgs)), dim=1).numpy(), labels
        if kind == "delays":
            xc, *_ = chunk_series(x, y)
            return model(xc).reshape(-1, N_CLASSES)[:len(x)].numpy(), y
        xt = torch.from_numpy(x)
        if kind == "lstm":
            xt = xt.unsqueeze(1).repeat(1, SEQ_LEN, 1)
        out = model(xt)
        return (out if kind in MSE_KINDS else F.log_softmax(out, dim=1)).numpy(), y


def predict(kind: str, model, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classi predette (argmax dei punteggi) e classi vere allineate."""
    scores, truth = predict_scores(kind, model, x, y)
    return scores.argmax(axis=1), truth


def calibrate(scores: np.ndarray, truth: np.ndarray, specification: str,
              steps: int = 31, span: float = 3.0) -> np.ndarray:
    """Offset additivi sui punteggi pre-ictale e ictale che massimizzano la balanced accuracy
    sulla validazione (una piccola penalita' preferisce offset vicini a zero).

    La specification sposta il peso fra le due classi: prediction -> pre-ictale, detection -> ictale.
    """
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


def build_timeline(pred: np.ndarray, true: np.ndarray, kind: str, max_bins: int = 300) -> dict:
    """Serie vero/predetto ridotte a ~300 celle; per ogni cella vale la classe piu'
    grave (ictale > pre-ictale > interictale), cosi' gli eventi brevi restano visibili."""
    n = len(true)
    size = max(1, -(-n // max_bins))
    bins = -(-n // size)
    pad = bins * size - n

    def reduce(a: np.ndarray) -> list[int]:
        return np.pad(a, (0, pad)).reshape(bins, size).max(axis=1).astype(int).tolist()

    return {"bins": bins, "points_per_bin": size, "unit": "window" if kind == "cnn" else "second",
            "true": reduce(true), "pred": reduce(pred)}


def evaluate(kind: str, model, prep, bias: np.ndarray, split: Split, group: bool) -> dict:
    z = prep(split.x, context=uses_context(kind))
    scores, true = predict_scores(kind, model, z[split.test], split.y[split.test])
    pred = (scores + bias).argmax(axis=1)
    if group:
        pred = group_filter(pred)
    result = {
        "preictal": class_metrics(pred, true, PREICTAL, scores[:, PREICTAL]),
        "ictal": class_metrics(pred, true, ICTAL, scores[:, ICTAL]),
        "interictal": class_metrics(pred, true, INTERICTAL, scores[:, INTERICTAL]),
        "n_test": int(len(true)),
        "support": {n: int((true == i).sum()) for i, n in enumerate(data.CLASS_NAMES)},
        "group": group,
        "timeline": build_timeline(pred, true, kind),
    }
    if group:
        result["alarms"] = {"preictal": _rising_edges(pred == PREICTAL),
                            "ictal": _rising_edges(pred == ICTAL)}
    return result
