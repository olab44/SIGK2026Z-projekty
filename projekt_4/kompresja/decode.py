"""CPU receiver. Only network.py, stream.py, shared decoder weights and one .nmc stream are needed."""

import hashlib

import numpy as np
import torch
import trimesh

from .network import Synthesis, partition
from .stream import unpack


def fingerprint(net):
    h = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().astype("<f4").tobytes())
    return h.digest()[:8]


def load_decoder(path):
    model = Synthesis()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def decode(blob, model, fixed=False):
    data, faces, bits = unpack(blob, b"fixed001" if fixed else fingerprint(model))
    graph = partition(faces, len(data))
    vertices = model(torch.from_numpy(data), graph, bits, fixed=fixed).numpy()
    if not np.isfinite(vertices).all():
        raise ValueError("Invalid reconstruction")
    return trimesh.Trimesh(vertices, faces, process=False)
