"""Compress a source OFF independently of QEM. The receiver reconstructs normalized coordinates."""

import io

import numpy as np
import torch
import trimesh

from .decode import decode, fingerprint
from .network import Autoencoder, partition
from .pool import counts, features, pool
from .stream import pack


def load_encoder(path):
    model = Autoencoder()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def encode_graph(model, graph_mesh, inputs, bits, fixed=False):
    """Emit complete graph connectivity and quantized graph-transform coefficients."""
    graph = partition(graph_mesh.faces, len(graph_mesh.vertices))
    tag = b"fixed001" if fixed else fingerprint(model.decoder)
    # Increase precision only if hard rounding collapses a triangle or a vertex pair.
    for depth in sorted({bits, min(14, bits + 2), 14}):
        codes, _ = model.analysis(inputs, graph, depth, fixed=fixed)
        assert torch.isfinite(codes).all() and torch.equal(codes, codes.round())
        blob = pack(codes.long().numpy(), np.asarray(graph_mesh.faces), depth, tag)
        reconstructed = decode(blob, model.decoder, fixed=fixed)
        xyz = np.asarray(reconstructed.vertices)
        if reconstructed.nondegenerate_faces().all() and len(
            np.unique(xyz.round(8), axis=0)
        ) == len(xyz):
            return blob, {"bits": depth, "anchors": len(graph[0]), "details": len(graph[1])}
    raise ValueError("Degenerate quantization at all supported precisions")


def normalize(path):
    # Same centring, scale, OFF precision and reload as the project's normalized references.
    mesh = trimesh.load(path, force="mesh")
    mesh.vertices -= mesh.bounding_box.centroid
    if mesh.extents.max() <= 0:
        raise ValueError("Empty extent")
    mesh.vertices /= mesh.extents.max() / 2
    raw = mesh.export(file_type="off").encode("ascii")
    return trimesh.load(io.BytesIO(raw), file_type="off", force="mesh")


def compress(source, model, profile, bits, preserve=False):
    mesh = pool(source)[profile]
    assert (counts(mesh) < counts(source)).all()
    blob, info = encode_graph(model, mesh, features(source, mesh), bits)
    if preserve:
        from .preserve import retry

        blob, info = retry(source, model, blob, info, encode_graph)
    return blob, info
