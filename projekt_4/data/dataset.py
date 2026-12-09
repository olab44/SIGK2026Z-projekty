"""Krok 9: Dataset PyTorch na siatkach zdecymowanych."""
import numpy as np
import torch
import trimesh
from torch.utils.data import Dataset

from common.io import load_mesh
from common.paths import DECIMATED, ORIGINAL_NORM, mesh_path
from data.split import load_split, parse_name


def apply_transform(points: np.ndarray, normals: np.ndarray, matrix: np.ndarray):
    """Transformacja diagonalna augmentacji; normalne przez odwrotność transpozycji.

    Użyć tej samej macierzy (`sample["transform"]`) dla celu. Przy det < 0
    (odbicie) dla siatki trzeba też odwrócić kolejność wierzchołków w ścianach
    (robi to trimesh.Trimesh.apply_transform).
    """
    points = points @ matrix.T
    normals = normals @ np.linalg.inv(matrix)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return points, normals


class MeshDataset(Dataset):
    """Element: punkty (N, 6) = xyz + normalne, próbkowane z siatki zdecymowanej.

    Punkty są losowane od nowa przy każdym wywołaniu. Ziarno pochodzi z generatora
    torch, więc set_seed() daje powtarzalność, a workery DataLoadera różne losowania.

    split: "train", "train_core", "val" albo "test".
    augment: odbicia osi, skalowanie anizotropowe i (opcjonalnie) szum; tylko trening.
    flip_axes: domyślnie x i y -- w ModelNet10 oś z jest pionem.
    noise_std: szum dodawany tylko do punktów wejściowych (domyślnie wyłączony).
    """

    def __init__(self, split: str, n_points: int = 2048, augment: bool = False,
                 flip_axes=(0, 1), scale_range=(0.9, 1.1), noise_std: float = 0.0):
        if augment and split == "test":
            raise ValueError("Augmentacje tylko dla treningu")
        splits = load_split()
        self.names = splits[split]
        classes = sorted({parse_name(r)[0] for r in splits["train"]})
        self.class_to_id = {c: i for i, c in enumerate(classes)}
        self.n_points = n_points
        self.augment = augment
        self.flip_axes = flip_axes
        self.scale_range = scale_range
        self.noise_std = noise_std
        # cache: 50 małych siatek mieści się w pamięci
        self.meshes: list[trimesh.Trimesh] = [load_mesh(mesh_path(DECIMATED, r)) for r in self.names]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        mesh, rel = self.meshes[index], self.names[index]
        rng = np.random.default_rng(int(torch.randint(0, 2**62, (1,))))
        points, faces = trimesh.sample.sample_surface(mesh, self.n_points, seed=rng)
        points = np.asarray(points)
        normals = np.array(mesh.face_normals[faces])

        matrix = np.eye(3)
        if self.augment:
            signs = np.ones(3)
            for axis in self.flip_axes:
                signs[axis] = rng.choice((-1.0, 1.0))
            matrix = np.diag(signs * rng.uniform(*self.scale_range, size=3))
            points, normals = apply_transform(points, normals, matrix)
            if self.noise_std > 0:
                points = points + np.clip(rng.normal(0.0, self.noise_std, points.shape),
                                          -3 * self.noise_std, 3 * self.noise_std)

        return {
            "points": torch.from_numpy(np.hstack([points, normals]).astype(np.float32)),
            "transform": torch.from_numpy(matrix.astype(np.float32)),
            "name": rel,
            "class_id": self.class_to_id[parse_name(rel)[0]],
            "orig_path": str(mesh_path(ORIGINAL_NORM, rel)),
        }
