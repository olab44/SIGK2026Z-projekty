"""Koder (nadawca, widzi M1 z dokładnymi pozycjami) i dekoder (odbiorca: M0 + cechy f0)."""
import torch
from torch import nn

from npm.features import face_features
from npm.meshconv import ConvBlock, MeshConv


class Encoder(nn.Module):
    """13 -> C -> C -> k na M1, avg-pool 4->1 do ścian M0; ReLU na wyjściu (cechy >= 0, kara L1)."""

    def __init__(self, c=64, k=8):
        super().__init__()
        self.b1, self.b2, self.out = ConvBlock(13, c), ConvBlock(c, c), MeshConv(c, k)

    def forward(self, v1_true, f1, nbr1):
        x = face_features(v1_true, f1)
        x = self.b2(self.b1(x, nbr1), nbr1)
        x = torch.relu(self.out(x, nbr1))
        return x.view(-1, 4, x.shape[-1]).mean(1)            # dzieci ściany f to 4f..4f+3


class Decoder(nn.Module):
    def __init__(self, c=64, k=8, hidden=128, use_conv=True):
        super().__init__()
        self.use_conv = use_conv
        if use_conv:
            self.b1, self.b2 = ConvBlock(13 + k, c), ConvBlock(c, c)
        else:  # ablacja: MLP bez sąsiadów
            self.mlp = nn.Sequential(nn.Linear(13 + k, c), nn.ReLU(), nn.Linear(c, c), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * c + 7, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.head[-1].weight)                  # start = zwykły podział środkowy
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, v0, f0, nbr0, edge_pq, edge_faces, f0_feat):
        x = torch.cat([face_features(v0, f0), f0_feat], 1)
        h = self.b2(self.b1(x, nbr0), nbr0) if self.use_conv else self.mlp(x)
        p, q = v0[edge_pq[:, 0]], v0[edge_pq[:, 1]]
        mid, vec = (p + q) / 2, (p - q).abs()                 # |wektor|: znak zależy od kolejności p,q
        ell = (p - q).norm(dim=-1, keepdim=True)
        ha, hb = h[edge_faces[:, 0]], h[edge_faces[:, 1]]
        z = torch.cat([ha + hb, (ha - hb).abs(), ell, vec, mid], 1)
        return mid + ell * self.head(z)                       # pozycje nowych wierzchołków


class NPM(nn.Module):
    def __init__(self, c=64, k=8, bits=8, use_conv=True):
        super().__init__()
        self.k, self.bits = k, bits
        self.encoder, self.decoder = Encoder(c, k), Decoder(c, k, use_conv=use_conv)

    def encode(self, b):
        return self.encoder(b["target_v1"], b["f1"], b["nbr1"])

    def decode(self, b, f0_feat):
        return self.decoder(b["v0"], b["f0"], b["nbr0"], b["edge_pq"], b["edge_faces"], f0_feat)


def budget(f0, ptr, fracs, bits, quant):
    """Zostawia ułamek `frac` ścian o największej normie (per siatka), reszta = 0; opcjonalnie
    kwantyzacja straight-through do `bits` bitów (skala = max po wybranych)."""
    out = torch.zeros_like(f0)
    for i, fr in enumerate(fracs):
        lo, hi = int(ptr[i]), int(ptr[i + 1])
        K = int(torch.ceil(torch.tensor(fr * (hi - lo))).item()) if fr > 0 else 0
        if K == 0:
            continue
        x = f0[lo:hi]
        idx = x.norm(dim=-1).topk(K).indices
        sel = x[idx]
        if quant:
            Q = 2 ** bits - 1
            s = sel.detach().max().clamp(min=1e-8)
            sel = sel + (torch.round(sel / s * Q) / Q * s - sel).detach()
        out[lo:hi] = out[lo:hi].index_copy(0, idx, sel)
    return out
