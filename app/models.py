"""Architetture di rete (porting di ``train_NN.m`` da MATLAB a PyTorch)."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .data import N_FEATURES

N_CLASSES = 3
WINDOW = 29      # lato dell'"immagine" 29x29 data in pasto alla CNN
POOL = 2         # lato (e passo) del max-pooling della CNN
SEQ_LEN = 1      # come nell'originale: ogni vettore di feature e' una sequenza di lunghezza 1
CHUNK = 256      # lunghezza dei segmenti temporali per la rete con ritardi

KINDS = ("multilayer", "delays", "cnn", "lstm", "autoencoder")


class Multilayer(nn.Module):
    """feedforwardnet(25): n_in -> 25 (logsig) -> 3 (purelin)."""

    def __init__(self, n_in: int = N_FEATURES, hidden: int = 25):
        super().__init__()
        self.hidden = nn.Linear(n_in, hidden)
        self.out = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):  # (B, 29)
        return self.out(torch.sigmoid(self.hidden(x)))


class LayerRecurrent(nn.Module):
    """layrecnet(1:2, 10): lo strato nascosto riceve i propri output ai ritardi 1 e 2."""

    def __init__(self, n_in: int = N_FEATURES, hidden: int = 10, delays: int = 2):
        super().__init__()
        self.hidden_size = hidden
        self.inp = nn.Linear(n_in, hidden)
        self.rec = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(delays)])
        self.out = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):  # (B, T, 29) -> (B, T, 3)
        b, t, _ = x.shape
        pre = self.inp(x)
        hist = [x.new_zeros(b, self.hidden_size) for _ in self.rec]  # h[t-1], h[t-2]
        outs = []
        for step in range(t):
            a = pre[:, step]
            for layer, h_prev in zip(self.rec, hist):
                a = a + layer(h_prev)
            h = torch.sigmoid(a)
            hist = [h] + hist[:-1]
            outs.append(h)
        return self.out(torch.stack(outs, dim=1))


class CNN(nn.Module):
    """Input 1xFx29 (feature x tempo) -> conv5x5(20) -> ReLU -> maxpool2 -> FC(3)."""

    def __init__(self, n_in: int = N_FEATURES):
        super().__init__()
        self.conv = nn.Conv2d(1, 20, kernel_size=5)
        self.fc = nn.Linear(20 * ((n_in - 4) // POOL) * ((WINDOW - 4) // POOL), N_CLASSES)

    def forward(self, x):  # (B, 1, F, 29)
        x = F.max_pool2d(F.relu(self.conv(x)), POOL, POOL)
        return self.fc(x.flatten(1))


class LSTM(nn.Module):
    """LSTM(75), output dell'ultimo passo, poi FC(3)."""

    def __init__(self, n_in: int = N_FEATURES, hidden: int = 75):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):  # (B, T, 29)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


class SparseAutoencoder(nn.Module):
    """Encoder sigmoidale + decoder lineare (``DecoderTransferFunction='purelin'``)."""

    def __init__(self, n_in: int, n_hidden: int):
        super().__init__()
        self.enc = nn.Linear(n_in, n_hidden)
        self.dec = nn.Linear(n_hidden, n_in)

    def encode(self, x):
        return torch.sigmoid(self.enc(x))

    def forward(self, x):
        h = self.encode(x)
        return self.dec(h), h

    def loss(self, x, l2: float = 0.001, sparsity_weight: float = 4.0, rho: float = 0.05):
        """MSE + L2 sui pesi + penalita' di sparsita' (divergenza KL), come ``trainAutoencoder``."""
        recon, h = self(x)
        mse = F.mse_loss(recon, x)
        l2_term = 0.5 * (self.enc.weight.pow(2).sum() + self.dec.weight.pow(2).sum())
        rho_hat = h.mean(0).clamp(1e-6, 1 - 1e-6)
        kl = (rho * torch.log(rho / rho_hat) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))).sum()
        return mse + l2 * l2_term + sparsity_weight * kl


class StackedAutoencoder(nn.Module):
    """encoder1 -> encoder2 -> softmax (``stack(autoenc1, autoenc2, softnet)``)."""

    def __init__(self, enc1: int, enc2: int, n_in: int = N_FEATURES):
        super().__init__()
        self.enc1_size, self.enc2_size = enc1, enc2
        self.ae1 = SparseAutoencoder(n_in, enc1)
        self.ae2 = SparseAutoencoder(enc1, enc2)
        self.softmax = nn.Linear(enc2, N_CLASSES)  # i logit; la softmax e' nella cross-entropy

    def forward(self, x):
        return self.softmax(self.ae2.encode(self.ae1.encode(x)))


def build_model(kind: str, enc1: int = 25, enc2: int = 25, n_in: int = N_FEATURES) -> nn.Module:
    if kind == "multilayer":
        return Multilayer(n_in)
    if kind == "delays":
        return LayerRecurrent(n_in)
    if kind == "cnn":
        return CNN(n_in)
    if kind == "lstm":
        return LSTM(n_in)
    if kind == "autoencoder":
        return StackedAutoencoder(enc1, enc2, n_in)
    raise ValueError(f"Rete sconosciuta: {kind}")


# --------------------------------------------------------------------------- #
# Descrizione a strati (per la UI): calcolata dalle shape reali del state_dict
# --------------------------------------------------------------------------- #
def layer_specs(kind: str, shapes: dict[str, tuple[int, ...]], n_in: int, seq_len: int = SEQ_LEN) -> list[dict]:
    """Strati di una rete salvata, dalle shape dei suoi tensori (funzione pura, nessun tensore).

    Ogni strato e' ``{name, kind, label, units, shape, activation?, params, ...}``:
    * ``units``: neuroni (dense/recurrent/lstm/encoder/output), filtri (conv/pool), elementi (flatten),
      feature (input);
    * ``shape``: forma dell'uscita per un campione, senza batch (es. conv ``[20, 25, 25]``);
    * ``params``: parametri addestrabili dello strato. Ogni chiave del state_dict appartiene a uno strato
      solo, quindi la somma dei ``params`` e' sempre il numero totale di parametri della rete;
    * ``decoderParams`` (solo encoder degli autoencoder): la parte di ``params`` che e' il decoder, usato solo
      per il pre-addestramento; ``params - decoderParams`` e' quanto serve all'inferenza.
    Solleva ``ValueError`` se una chiave non e' assegnata a nessuno strato o se mancano quelle attese.
    """
    shapes = {k: tuple(int(d) for d in v) for k, v in shapes.items()}
    used: set[str] = set()

    def take(*prefixes: str) -> int:
        keys = [k for k in shapes if k not in used and k.startswith(prefixes)]
        if not keys:
            raise KeyError(prefixes)
        used.update(keys)
        return sum(math.prod(shapes[k]) for k in keys)

    def layer(name: str, lkind: str, label: str, units: int, shape: list[int], params: int = 0, **extra) -> dict:
        out = {"name": name, "kind": lkind, "label": label, "units": units, "shape": shape}
        out.update({k: v for k, v in extra.items() if v is not None})
        out["params"] = params
        return out

    act_out = "linear" if kind in ("multilayer", "delays") else "softmax"  # MSE: uscite lineari; altrimenti logit + softmax
    try:
        if kind == "multilayer":
            hidden, n = shapes["hidden.weight"]
            classes = shapes["out.weight"][0]
            layers = [
                layer("input", "input", "Input", n, [n]),
                layer("hidden", "dense", "Hidden", hidden, [hidden], take("hidden."), activation="sigmoid"),
                layer("output", "output", "Output", classes, [classes], take("out."), activation=act_out),
            ]
        elif kind == "delays":
            hidden, n = shapes["inp.weight"]
            classes = shapes["out.weight"][0]
            n_delays = sum(1 for k in shapes if k.startswith("rec.") and k.endswith(".weight"))
            layers = [
                layer("input", "input", "Input", n, [n]),
                layer("recurrent", "recurrent", "Recurrent", hidden, [hidden], take("inp.", "rec."),
                      activation="sigmoid", delays=list(range(1, n_delays + 1))),
                layer("output", "output", "Output", classes, [classes], take("out."), activation=act_out),
            ]
        elif kind == "cnn":
            filters, _, kh, kw = shapes["conv.weight"]
            fc_in, classes = shapes["fc.weight"][1], shapes["fc.weight"][0]
            h, w = n_in - kh + 1, WINDOW - kw + 1
            ph, pw = h // POOL, w // POOL
            if fc_in != filters * ph * pw:
                raise ValueError("Ingresso del layer finale incoerente con convoluzione e pooling")
            layers = [
                layer("input", "input", "Input", n_in, [1, n_in, WINDOW]),
                layer("conv", "conv", f"Conv {kh}×{kw}", filters, [filters, h, w], take("conv."),
                      activation="relu", kernel=[kh, kw]),
                layer("pool", "pool", f"Max-pool {POOL}", filters, [filters, ph, pw], pool=POOL),
                layer("flatten", "flatten", "Flatten", fc_in, [fc_in]),
                layer("output", "output", "Output", classes, [classes], take("fc."), activation=act_out),
            ]
        elif kind == "lstm":
            n = shapes["lstm.weight_ih_l0"][1]
            hidden = shapes["lstm.weight_hh_l0"][1]
            classes = shapes["fc.weight"][0]
            layers = [
                layer("input", "input", "Input", n, [seq_len, n], steps=seq_len),
                layer("lstm", "lstm", "LSTM", hidden, [hidden], take("lstm."), steps=seq_len),
                layer("output", "output", "Output", classes, [classes], take("fc."), activation=act_out),
            ]
        elif kind == "autoencoder":
            e1, n = shapes["ae1.enc.weight"]
            e2 = shapes["ae2.enc.weight"][0]
            classes = shapes["softmax.weight"][0]
            dec1, dec2 = take("ae1.dec."), take("ae2.dec.")  # il decoder e' conteggiato nel proprio encoder
            layers = [
                layer("input", "input", "Input", n, [n]),
                layer("encoder1", "encoder", "Sparse AE 1", e1, [e1], take("ae1.enc.") + dec1,
                      activation="sigmoid", decoderParams=dec1),
                layer("encoder2", "encoder", "Sparse AE 2", e2, [e2], take("ae2.enc.") + dec2,
                      activation="sigmoid", decoderParams=dec2),
                layer("output", "output", "Softmax", classes, [classes], take("softmax."), activation=act_out),
            ]
        else:
            raise ValueError(f"Rete sconosciuta: {kind}")
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(f"Strati non ricavabili dal state_dict di '{kind}': {e}") from e
    if used != set(shapes):
        raise ValueError(f"Chiavi del state_dict non assegnate a nessuno strato: {sorted(set(shapes) - used)}")
    if sum(layer["params"] for layer in layers) != sum(math.prod(s) for s in shapes.values()):
        raise ValueError("La somma dei parametri degli strati non coincide con quella della rete")
    return layers
