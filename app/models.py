"""Architetture di rete (porting di ``train_NN.m`` da MATLAB a PyTorch)."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .data import N_FEATURES

N_CLASSES = 3
WINDOW = 29      # lato dell'"immagine" 29x29 data in pasto alla CNN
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
        self.fc = nn.Linear(20 * ((n_in - 4) // 2) * ((WINDOW - 4) // 2), N_CLASSES)

    def forward(self, x):  # (B, 1, F, 29)
        x = F.max_pool2d(F.relu(self.conv(x)), 2, 2)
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
