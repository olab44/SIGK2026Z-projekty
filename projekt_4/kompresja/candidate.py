"""Model C. Redukcja grafu do ustalonego limitu ścian i kodowanie geometrii."""

import numpy as np
import torch
import trimesh
from torch import nn

from . import parts
from .encode import encode_graph
from .network import Autoencoder, partition
from .pool import features

RATIOS = (5, 10, 20, 40)


def target(mesh, pct):
    return max(4, round(len(mesh.faces) * pct / 100))


def topology(orig, pct, protect=True):
    reduced = parts.simplify(orig.copy(), target(orig, pct), protect=protect)
    if not (
        np.isfinite(reduced.vertices).all()
        and reduced.nondegenerate_faces().all()
        and 0 < len(reduced.faces) < len(orig.faces)
        and reduced.area > 0
    ):
        raise ValueError("Nie udało się uzyskać poprawnej siatki o mniejszej liczbie ścian.")
    return reduced


class Codec(Autoencoder):
    def __init__(self):
        super().__init__()
        # The 11th channel encodes the requested face budget, the 12th local edge scale.
        self.encoder.mix[0] = nn.Linear(12, 32)
        # Start with small movements on the reduced graph.
        nn.init.constant_(self.encoder.mix[-1].bias, -2.0)


def inputs(orig, m, pct, seed=100):
    xyz, stats, vec = features(orig, m, seed)
    edges = np.asarray(m.edges_unique)
    shortest = np.full(len(m.vertices), np.inf)
    np.minimum.at(shortest, edges.ravel(), np.repeat(m.edges_unique_length, 2))
    stats = torch.cat(
        (
            stats,
            torch.full((len(xyz), 1), np.log2(pct / 10.0), dtype=torch.float32),
            torch.tensor(np.log1p(100 * shortest)[:, None], dtype=torch.float32),
        ),
        1,
    )
    # Bound moves on short edges so a proposed correction cannot span a thin part.
    lim = torch.tensor(np.minimum(0.025, 0.08 * shortest), dtype=torch.float32)
    vec = vec * (lim[:, None] / vec.norm(dim=2).clamp(min=1e-8)).clamp(max=1)[:, :, None]
    return xyz, stats, vec


def load_net(path):
    model = Codec()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


@torch.no_grad()
def encode_mesh(orig, m, model, pct, bits=10):
    # If two distinct sites coincide even at 14 bits, recode the reduced valid mesh.
    feat = inputs(orig, m, pct)
    for attempt in range(4):
        try:
            blob, info = encode_graph(model, m, feat, bits)
            return blob, dict(info, recodes=attempt)
        except ValueError as exc:
            if "Degenerate quantization" not in str(exc):
                raise
            graph = partition(m.faces, len(m.vertices))
            codes, _ = model.analysis(feat, graph, 14)
            xyz = model.decoder(codes, graph, 14).numpy()
            new = trimesh.Trimesh(xyz, m.faces, process=False)
            new.merge_vertices()
            new.update_faces(new.unique_faces())
            new.update_faces(new.nondegenerate_faces())
            new.remove_unreferenced_vertices()
            if len(new.faces) == 0:
                raise
            m = new
            feat = inputs(orig, m, pct)
            feat[2].zero_()
            bits = 14
    raise ValueError("Cannot retain valid mesh under 14-bit quantization")
