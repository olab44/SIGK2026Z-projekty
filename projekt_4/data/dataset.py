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
                 flip_axes=(0, 1), scale_range=(0.9, 1.1), noise_std: float = 0.0,
                 with_gt: bool = True, n_gt: int = 4096, with_graph: bool = False,
                 fixed: bool | None = None, decimated_dir=DECIMATED, names=None):
        if augment and split == "test":
            raise ValueError("Augmentacje tylko dla treningu")
        splits = load_split()
        self.names = list(names) if names is not None else splits[split]
        classes = sorted({parse_name(r)[0] for r in splits["train"]})
        self.class_to_id = {c: i for i, c in enumerate(classes)}
        self.n_points = n_points
        self.augment = augment
        self.flip_axes = flip_axes
        self.scale_range = scale_range
        self.noise_std = noise_std
        # cache: 50 małych siatek mieści się w pamięci
        self.meshes: list[trimesh.Trimesh] = [load_mesh(mesh_path(decimated_dir, r)) for r in self.names]
        self.with_gt, self.n_gt, self.with_graph = with_gt, n_gt, with_graph
        # val/test: stałe losowanie (powtarzalne wartości strat)
        self.fixed = split in ("val", "test") if fixed is None else fixed
        self.gt_meshes = ([load_mesh(mesh_path(ORIGINAL_NORM, r)) for r in self.names]
                          if with_gt else None)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        mesh, rel = self.meshes[index], self.names[index]
        if self.fixed:
            rng = np.random.default_rng(10_000 + index)
        else:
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
            # powrót do [-1,1]^3: wspólny współczynnik wg bboxa celu po transformacji
            ref = self.gt_meshes[index] if self.with_gt else mesh
            matrix = matrix / np.abs(ref.vertices @ matrix.T).max()
            points, normals = apply_transform(points, normals, matrix)
            if self.noise_std > 0:
                points = points + np.clip(rng.normal(0.0, self.noise_std, points.shape),
                                          -3 * self.noise_std, 3 * self.noise_std)
        flip = np.linalg.det(matrix) < 0

        out = {
            "points": torch.from_numpy(np.hstack([points, normals]).astype(np.float32)),
            "transform": torch.from_numpy(matrix.astype(np.float32)),
            "name": rel,
            "class_id": self.class_to_id[parse_name(rel)[0]],
            "orig_path": str(mesh_path(ORIGINAL_NORM, rel)),
        }
        if self.with_gt:
            gm = self.gt_meshes[index]
            gp, gf = trimesh.sample.sample_surface(gm, self.n_gt, seed=rng)
            gn = np.array(gm.face_normals[gf])
            gp, gn = apply_transform(np.asarray(gp), gn, matrix)
            out["gt_points"] = torch.from_numpy(gp.astype(np.float32))
            out["gt_normals"] = torch.from_numpy(gn.astype(np.float32))
        if self.with_graph:
            from common.geometry import faces_to_edge_index, vertex_normals
            v = torch.from_numpy((np.asarray(mesh.vertices) @ matrix.T).astype(np.float32))
            f = torch.from_numpy(np.asarray(mesh.faces).astype(np.int64))
            if flip:
                f = f[:, [0, 2, 1]]
            out.update(verts=v, faces=f, edge_index=faces_to_edge_index(f),
                       vert_normals=vertex_normals(v, f))
        return out


GRAPH_KEYS = ("verts", "faces", "edge_index", "vert_normals")


def collate(batch: list[dict]) -> dict:
    """Tensory o stałym rozmiarze są stackowane; graf siatki łączony w jeden duży graf
    (z przesunięciem indeksów) + `batch_index` wierzchołków."""
    out = {}
    for k in batch[0]:
        if k in GRAPH_KEYS:
            continue
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else v
    if "verts" in batch[0]:
        off, vs, fs, es, ns, bi = 0, [], [], [], [], []
        for i, b in enumerate(batch):
            n = len(b["verts"])
            vs.append(b["verts"]); ns.append(b["vert_normals"])
            fs.append(b["faces"] + off); es.append(b["edge_index"] + off)
            bi.append(torch.full((n,), i, dtype=torch.long)); off += n
        out.update(verts=torch.cat(vs), vert_normals=torch.cat(ns), faces=torch.cat(fs),
                   edge_index=torch.cat(es, 1), batch_index=torch.cat(bi))
    return out
