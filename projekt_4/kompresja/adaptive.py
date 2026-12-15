"""Adaptacyjne grupowanie wierzchołków i trzy kroki korekty geometrii."""

import numpy as np
import torch
import trimesh
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from torch import nn

from .pool import counts


def pairs(source, mesh, n, seed):
    """Approximate both directions of Chamfer with point pairs on the two surfaces."""
    src, _ = trimesh.sample.sample_surface(source, n, seed=seed)
    pts, fi, bary = trimesh.sample.sample_surface(mesh, n, seed=seed + 1, return_barycentric=True)
    nearest_src = cKDTree(src).query(pts)[1]
    nearest_pts = cKDTree(pts).query(src)[1]
    ids = np.r_[np.arange(n), nearest_pts]
    target = np.concatenate([src[nearest_src], src])
    return mesh.faces[fi[ids]], bary[ids], target - pts[ids]


def features(source, mesh, seed, n=12000):
    faces, bary, diff = pairs(source, mesh, n, seed)
    nv = len(mesh.vertices)
    spacing = np.sqrt(mesh.area / n)
    vectors, stats, mass = [], [], []
    for sl in [slice(0, n), slice(n, 2 * n)]:
        ix, w = faces[sl].ravel(), bary[sl].ravel()

        def pool(values, ix=ix, w=w):
            return np.bincount(ix, weights=w * np.repeat(values, 3), minlength=nv)

        total = np.bincount(ix, weights=w, minlength=nv)
        count = np.maximum(total, 1e-8)
        shift = np.stack([pool(x) for x in diff[sl].T], axis=1) / count[:, None]
        magnitude = np.linalg.norm(shift, axis=1)
        spread = pool(np.linalg.norm(diff[sl], axis=1)) / count
        stats.extend(
            [
                np.log1p(total),
                np.log1p(magnitude / spacing),
                np.log1p(spread / spacing),
                magnitude / (spread + 1e-8),
            ]
        )
        mass.append(total)
        vectors.append(shift)
    stats.append((mass[0] - mass[1]) / (mass[0] + mass[1] + 1e-8))
    stats.append(
        (vectors[0] * vectors[1]).sum(1)
        / (np.linalg.norm(vectors[0], axis=1) * np.linalg.norm(vectors[1], axis=1) + 1e-8)
    )
    return (
        torch.tensor(np.stack(stats, axis=1), dtype=torch.float32),
        torch.tensor(np.stack(vectors, axis=1), dtype=torch.float32),
    )


class ResidualNet(nn.Module):
    """Learn rotation-independent mixing weights and step sizes per vertex."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)
        )

    def forward(self, stats, vectors):
        gains = 1.5 * self.net(stats).sigmoid()
        return (vectors * gains[:, :, None]).sum(1)


def stabilize(initial, mesh, delta):
    """Keep neighbouring vertices together and reject large changes in triangle orientation."""
    edge_count = len(mesh.edges_unique)
    n = len(mesh.vertices)
    graph = coo_matrix(
        (
            np.tile([1.0, -1.0], edge_count),
            (np.repeat(np.arange(edge_count), 2), mesh.edges_unique.ravel()),
        ),
        shape=(edge_count, n),
    ).tocsr()
    # Stronger smoothing across very short edges, especially on thin structures.
    strength = (0.03 / mesh.edges_unique_length.clip(min=1e-5)) ** 2
    lap = graph.T @ graph.multiply(strength[:, None])
    step = spsolve(eye(n, format="csr") + lap, delta)
    step = np.clip(mesh.vertices + step, -1, 1) - mesh.vertices
    faces = initial.faces
    ref = initial.face_normals
    for _ in range(32):
        trial = mesh.vertices + step
        a, b, c = trial[faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        bad = (cross * ref).sum(1) < np.maximum(
            0.10 * initial.area_faces, 0.25 * np.linalg.norm(cross, axis=1)
        )
        bad &= np.linalg.norm(ref, axis=1) > 0.5
        if not bad.any():
            return trial
        step[np.unique(faces[bad])] *= 0.5
    return mesh.vertices.copy()


@torch.no_grad()
def encode(orig, initial, model, rounds):
    mesh = initial.copy()
    for j in range(rounds):
        stats, vectors = features(orig, mesh, seed=600 + 2 * j)
        delta = model(stats, vectors)
        mesh.vertices = stabilize(initial, mesh, delta.numpy())
    return mesh


def risk(out, orig):
    def far(a, b, seed):
        p = trimesh.sample.sample_surface(a, 1500, seed=seed)[0]
        return float((trimesh.proximity.closest_point(b, p)[1] > 0.04).mean())

    return max(far(out, orig, 861), far(orig, out, 862))


def compress(original, candidates, model):
    # Budget comes from original vertex count. Never read a reference simplification.
    profile = "small"
    mesh = encode(original, candidates[profile], model, 3)
    before = after = risk(mesh, original)
    if before > 0.20 and len(candidates["detail"].vertices) > len(candidates["small"].vertices):
        other = encode(original, candidates["detail"], model, 3)
        score = risk(other, original)
        if score < before:
            mesh, profile, after = other, "detail", score
    assert (counts(mesh) < counts(original)).all()
    assert np.max(np.abs(mesh.vertices)) <= 1.00001
    assert np.isfinite(mesh.vertices).all() and mesh.nondegenerate_faces().all()
    return mesh, {"profile": profile, "initial_risk": before, "final_risk": after}
