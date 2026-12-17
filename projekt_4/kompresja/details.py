"""Sparse view-depth and sharp-edge terms for the CPU graph codec.

The coarse topology is fixed. Correspondences and visibility are frozen on
the initial graph, so these losses are intended for small vertex updates.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .outline import FRAMES

SIZE = 96
SCALE = (SIZE - 1) / (2 * np.sqrt(3.0))
AXES = []
for _i, _frame in enumerate(FRAMES):
    _xy = _frame.numpy()
    # outline.py swaps x and y on alternate views.
    AXES.append(np.column_stack((_xy, (-1) ** _i * np.cross(*_xy.T))))


def _expand(counts):
    i = np.repeat(np.arange(len(counts)), counts)
    return i, np.arange(len(i)) - (np.cumsum(counts) - counts)[i]


def _raster(mesh, axes):
    """Two-sided orthographic z-buffer. Emit only covered pixels and triangles."""
    v = np.asarray(mesh.vertices) @ axes
    v[:, :2] = v[:, :2] * SCALE + (SIZE - 1) * 0.5
    f = np.asarray(mesh.faces)
    # Expand vertical spans, then horizontal spans to avoid large bounding boxes.
    f = np.take_along_axis(f, np.argsort(v[f, 1], axis=1), axis=1)
    start = np.ceil(v[:, 1]).astype(int).clip(0, SIZE)
    ids, dy = _expand(start[f[:, 2]] - start[f[:, 0]])
    lo, mid, hi = f[ids].T
    y = start[lo] + dy
    a, b = np.where(y < start[mid], lo, mid), np.where(y < start[mid], mid, hi)

    def intercept(a, b):
        x0, y0 = v[a, :2].T
        x1, y1 = v[b, :2].T
        return x0 + (y - y0) * (x1 - x0) / (y1 - y0)

    p, q = intercept(lo, hi), intercept(a, b)
    left = np.ceil(np.minimum(p, q)).astype(int).clip(0, SIZE)
    right = np.ceil(np.maximum(p, q)).astype(int).clip(0, SIZE)
    rows, dx = _expand(right - left)
    x, y = left[rows] + dx, y[rows]
    tri = f[ids[rows]]
    a, b, c = v[tri].transpose(1, 0, 2)
    b, c = b - a, c - a
    cross = np.cross(b, c)
    det = cross[:, 2]
    valid = np.abs(det) > 1e-10
    det = np.where(valid, det, 1.0)
    u = ((x - a[:, 0]) * c[:, 1] - (y - a[:, 1]) * c[:, 0]) / det
    w = ((y - a[:, 1]) * b[:, 0] - (x - a[:, 0]) * b[:, 1]) / det
    z = a[:, 2] + u * b[:, 2] + w * c[:, 2]
    pix = y * SIZE + x
    depth = np.full(SIZE * SIZE, -np.inf)
    np.maximum.at(depth, pix[valid], z[valid])
    winner = np.full(SIZE * SIZE, -1, dtype=int)
    hit = np.flatnonzero(valid & (z == depth[pix]))
    winner[pix[hit]] = hit
    keep = winner[winner >= 0]
    bary = np.column_stack((1 - u[keep] - w[keep], u[keep], w[keep]))
    # First-order change of depth at fixed screen coordinates. Bound the
    # derivatives at grazing angles where a tiny shift changes visibility.
    normal = cross[keep] / det[keep, None]
    normal[:, :2] = np.clip(normal[:, :2] * SCALE, -3, 3)
    return depth, tri[keep], bary, normal @ axes.T


def _creases(mesh):
    """Feature edges from open boundaries and unsigned normal changes over 35°."""
    faces = np.asarray(mesh.faces)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    if not len(edges):
        return edges
    keys = edges[:, 0] * len(mesh.vertices) + edges[:, 1]
    order = np.argsort(keys)
    starts = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0])
    n = np.asarray(mesh.face_normals)[order // 3]
    dot = np.abs(np.einsum("ij,ij->i", n, n[starts].repeat(np.diff(np.r_[starts, len(n)]), axis=0)))
    sharp = (np.diff(np.r_[starts, len(n)]) == 1) | (np.minimum.reduceat(dot, starts) < 0.819152)
    return edges[order[starts[sharp]]]


def _probes(mesh, count=1536):
    """Stratified sampling by feature length, including short mesh boundaries."""
    e = _creases(mesh)
    if not len(e):
        return None
    v = np.asarray(mesh.vertices)
    lengths = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    cdf = lengths.cumsum()
    if cdf[-1] <= 0:
        return None
    pos = (np.arange(count) + 0.5) * (cdf[-1] / count)
    idx = np.searchsorted(cdf, pos)
    t = 1 - (cdf[idx] - pos) / lengths[idx].clip(min=1e-15)
    e = e[idx]
    p = v[e[:, 0]] * (1 - t[:, None]) + v[e[:, 1]] * t[:, None]
    return v, e, p, t


def _match(src, dst):
    """Match to finite segments, avoiding a distance penalty along a straight edge."""
    p = src[2]
    v, e, q, _ = dst
    indices = e[cKDTree(q).query(p)[1]]
    a, b = v[indices[:, 0]], v[indices[:, 1]]
    d = b - a
    t = (((p - a) * d).sum(1) / (d * d).sum(1).clip(min=1e-15)).clip(0, 1)
    return indices, t, a + t[:, None] * d


class Details:
    def __init__(self, original, mesh):
        self.source = original
        self.mesh = mesh
        self.vertices = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32)
        self.views = {}
        self.edge_data = None

    def _view(self, i):
        axes = AXES[i]
        ref = _raster(self.source, axes)[0]
        z, tri, bary, normal = _raster(self.mesh, axes)
        ids = np.flatnonzero(np.isfinite(z))
        take = np.flatnonzero(np.isfinite(ref[ids]))
        if len(take) > 512:
            take = np.random.default_rng(i).choice(take, 512, replace=False)
        residual = z[ids[take]] - ref[ids[take]]
        return (
            torch.from_numpy(tri[take]),
            torch.Tensor(bary[take]),
            torch.Tensor(normal[take]),
            torch.Tensor(residual),
        )

    def depth_loss(self, xyz, view):
        if view not in self.views:
            self.views[view] = self._view(view)
        tri, w, normal, residual = self.views[view]
        if not len(tri):
            return xyz.sum() * 0.0
        motion = ((xyz - self.vertices)[tri] * w.unsqueeze(-1)).sum(1)
        error = residual + (motion * normal).sum(1)
        return (error.square() + 1e-6).sqrt().mean() - 0.001

    def edge_loss(self, xyz):
        if self.edge_data is None:
            ref, pred = _probes(self.source), _probes(self.mesh)
            self.edge_data = ()
            if ref is not None and pred is not None:
                e, t, _ = _match(ref, pred)
                target = _match(pred, ref)[2]
                self.edge_data = (
                    torch.from_numpy(np.vstack((e, pred[1]))),
                    torch.Tensor(np.r_[t, pred[3]])[:, None],
                    torch.Tensor(np.vstack((ref[2], target))),
                )
        if not self.edge_data:
            return xyz.sum() * 0.0
        e, t, target = self.edge_data
        error = torch.lerp(xyz[e[:, 0]], xyz[e[:, 1]], t.to(xyz.dtype)) - target
        return (error.square().sum(1) + 1e-6).sqrt().mean() - 0.001
