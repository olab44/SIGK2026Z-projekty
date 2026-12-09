"""Wczytywanie, zapis i rozmiary siatek."""
import os
from pathlib import Path

import trimesh

from common.paths import MESH_EXT


def load_mesh(path) -> trimesh.Trimesh:
    return trimesh.load(path, force="mesh")


def save_mesh(mesh: trimesh.Trimesh, path) -> None:
    path = Path(path)
    if path.suffix.lower() != MESH_EXT:
        raise ValueError(f"Format wyjściowy to {MESH_EXT}, dostałem: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)


def file_size(path) -> int:
    return os.path.getsize(path)


def raw_size(mesh: trimesh.Trimesh) -> int:
    """Rozmiar niezależny od formatu: float32 xyz + int32 indeksy ścian."""
    return len(mesh.vertices) * 12 + len(mesh.faces) * 12
