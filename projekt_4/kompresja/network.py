"""Learned graph prediction plus quantized innovations. The decoder only needs this module."""

import numpy as np
import torch
from torch import nn


def partition(faces, n):
    """Choose anchors from indices alone. Both sides reproduce the same partition."""
    nbr = [set() for _ in range(n)]
    for i, j, k in np.asarray(faces).tolist():
        nbr[i].update((j, k))
        nbr[j].update((i, k))
        nbr[k].update((i, j))
    degree = np.array([len(row) for row in nbr])
    anchor = set()
    for i in np.argsort(-degree, kind="stable").tolist():
        if len(nbr[i] & anchor) < 2:
            anchor.add(i)
    anchors = sorted(anchor)
    details = sorted(set(range(n)) - anchor)
    lookup = {v: i for i, v in enumerate(anchors)}
    edges, feat = [], []
    for k, i in enumerate(details):
        group = sorted(nbr[i] & anchor)
        for j in group:
            edges.append([k, lookup[j]])
            feat.append(
                [
                    np.log1p(degree[i]),
                    np.log1p(degree[j]),
                    len(nbr[i] & nbr[j]) / degree[j],
                    1 / len(group),
                ]
            )
    return (
        torch.tensor(anchors, dtype=torch.long),
        torch.tensor(details, dtype=torch.long),
        torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.tensor(feat, dtype=torch.float32).reshape(-1, 4),
    )


class Synthesis(nn.Module):
    """Per-edge attention predicts detail coordinates and residual scales from anchors."""

    def __init__(self):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 2)
        )

    def predict(self, anchors, graph, fixed=False):
        _, d, (i, j), struct = graph
        values = anchors[j]

        def pool(x):
            return x.new_zeros((len(d), x.size(1))).index_add_(0, i, x)

        if fixed:
            return pool(values * struct[:, 3:]), torch.full((len(d), 3), 0.08)
        mean = pool(values * struct[:, 3:])
        rel = values - mean[i]
        rms = (pool(rel.square() * struct[:, 3:]) + 1e-6).sqrt()
        # Shared MLP for each coordinate. Features invariant to sign and axis permutations.
        attributes = torch.cat(
            [
                struct[:, None, :].expand(-1, 3, -1),
                torch.stack(
                    [rel.abs(), rms[i], rel * mean[i], rel.norm(dim=1, keepdim=True).expand(-1, 3)],
                    -1,
                ),
            ],
            -1,
        )
        weight, logscale = self.msg(attributes).unbind(2)
        weight = torch.exp(weight.clamp(-6, 6))
        den = pool(weight)
        pred = pool(weight * values) / den
        scale = 0.08 * (pool(weight * logscale) / den).clamp(-2.2, 2.2).exp()
        return pred.clamp(-1, 1), scale

    def forward(self, symbols, graph, bits, fixed=False):
        a, d, _, _ = graph
        z = symbols.float() * (2.0 / ((1 << bits) - 1)) - 1
        anchors = z[a]
        pred, scale = self.predict(anchors, graph, fixed)
        detail = pred + scale * torch.sinh(z[d] * torch.asinh(2.0 / scale))
        verts = torch.zeros_like(z)
        verts[a], verts[d] = anchors, detail.clamp(-1, 1)
        return verts


class Analysis(nn.Module):
    """Neural pooling moves each site in response to original and pooled surface errors."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)
        )

    def forward(self, features):
        xyz, stats, vec = features
        gains = 2.5 * self.mix(stats).sigmoid()
        return (xyz + (vec * gains[:, :, None]).sum(1)).clamp(-1, 1)


def quantize(x, bits):
    v = (x.clamp(-1, 1) + 1) * (((1 << bits) - 1) / 2)
    # Straight-through backward pass with exact integer codes on the forward pass.
    return v + (v.round() - v).detach()


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Analysis()
        self.decoder = Synthesis()

    def analysis(self, features, graph, bits, fixed=False):
        a, d, _, _ = graph
        xyz = features[0] if fixed else self.encoder(features)
        anchor_codes = quantize(xyz[a], bits)
        anchors = anchor_codes * (2.0 / ((1 << bits) - 1)) - 1
        pred, scale = self.decoder.predict(anchors.detach(), graph, fixed)
        residual = xyz[d] - pred
        z = torch.asinh(residual / scale) / torch.asinh(2.0 / scale)
        codes = torch.zeros_like(xyz)
        codes[a], codes[d] = anchor_codes, quantize(z, bits)
        # Train graph predictions on detached geometry, without incentivizing collapse.
        err = xyz[d].detach() - pred
        if not len(d):
            nll = torch.zeros(())
        else:
            nll = (torch.log(scale) + torch.log1p((err / scale).square())).mean()
        return codes, nll

    def forward(self, features, graph, bits):
        codes, nll = self.analysis(features, graph, bits)
        return self.decoder(codes, graph, bits), nll
