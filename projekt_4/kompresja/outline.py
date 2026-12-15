"""Orthographic silhouette IoU using exact interval unions along fixed scanlines."""

import numpy as np
import torch

Y = (np.arange(128) + 0.5 - 64) * (np.sqrt(3) / 64)
STRIDE = 16.0  # order intervals from different rows without overlap


def cameras():
    # Held-out evaluation uses other directions and a separate rasterizer.
    for i in range(12):
        yaw, pitch = np.deg2rad([11 + (i % 4) * 45 + (i // 4) * 90, [4, 24, 59][i // 4]])
        right = np.array([-np.sin(yaw), np.cos(yaw), 0])
        ray = [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]
        axes = [right, np.cross(ray, right)]
        yield torch.tensor(np.column_stack(axes[::-1] if i % 2 else axes))


FRAMES = tuple(cameras())


def outline(xy, faces):
    """Return alternating left/right union endpoints and the edges that created them."""
    row_at = np.searchsorted(Y, xy[:, 1])
    tri = np.take_along_axis(faces, np.argsort(xy[faces, 1], axis=1), axis=1)
    lo, mid, hi = tri.T
    count = row_at[hi] - row_at[lo]
    idx = np.repeat(np.arange(len(tri)), count)
    if not len(idx):
        return np.empty(0), None
    row = row_at[lo[idx]] + np.arange(len(idx)) - np.repeat(np.cumsum(count) - count, count)
    a, b, c = lo[idx], mid[idx], hi[idx]
    lower = row < row_at[b]
    # The long edge and exactly one of the shorter edges span this scanline.
    u = np.column_stack((a, np.where(lower, a, b)))
    v = np.column_stack((c, np.where(lower, b, c)))
    t = (Y[row, None] - xy[u, 1]) / (xy[v, 1] - xy[u, 1])
    x = xy[u, 0] + t * (xy[v, 0] - xy[u, 0]) + row[:, None] * STRIDE
    side = (x[:, 0] > x[:, 1]).astype(int)
    ix = np.arange(len(row))
    left, right = x[ix, side], x[ix, 1 - side]
    order = np.argsort(left)
    reach = np.maximum.accumulate(right[order])
    start = np.flatnonzero(np.r_[True, left[order[1:]] > reach[:-1] + 1e-10])
    last = np.r_[start[1:] - 1, len(order) - 1]
    widest = np.maximum.accumulate(np.where(np.r_[True, np.diff(reach) > 0], ix, 0))
    i, j = order[start], order[widest[last]]
    pair = np.column_stack((i, j)).ravel(), np.column_stack((side[i], 1 - side[j])).ravel()
    return x[pair], (u[pair], v[pair], Y[row[pair[0]]])


def widths(bounds):
    return bounds[1::2] - bounds[::2]


def silhouette_loss(xy, faces, target):
    """IoU loss, piecewise differentiable through the visible silhouette edges."""
    x, edges = outline(xy.detach().numpy(), faces)
    if edges is None or not len(target):
        return xy.sum() * 0.0 + float(len(x) != len(target))
    # Keep visibility decisions fixed for this backward pass. Recompute the
    # edge intersections in PyTorch to differentiate both coordinates.
    u, v, y = edges
    a, b = xy[u], xy[v]
    t = (torch.from_numpy(y) - a[:, 1]) / (b[:, 1] - a[:, 1])
    pred = a[:, 0] + t * (b[:, 0] - a[:, 0])
    # F(x) = total target width before x. Integrating a binary target mask
    # over each predicted interval gives intersection = F(right) - F(left).
    k = np.searchsorted(target, x)
    prefix = np.r_[0.0, np.cumsum(widths(target))]
    f = prefix[k // 2] + (k % 2) * (x - target[(k - 1).clip(min=0)])
    # dF/dx equals occupancy, averaging the two one-sided derivatives at ties.
    inside = 0.5 * (k % 2 + np.searchsorted(target, x, side="right") % 2)
    integral = torch.from_numpy(f) + torch.from_numpy(inside) * (pred - pred.detach())
    intersection = widths(integral).sum()
    union = widths(pred).sum() + float(prefix[-1]) - intersection
    return 1.0 - intersection / union.clamp(min=1e-12)


class Silhouettes:
    def __init__(self, original, mesh):
        self.vertices = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float64)
        self.faces = np.asarray(mesh.faces)
        self.original = original
        self.targets = {}

    def loss(self, delta, views):
        v = self.vertices + delta.double()
        losses = []
        for i in views:
            frame = FRAMES[i]
            if i not in self.targets:
                xy = np.asarray(self.original.vertices) @ frame.numpy()
                self.targets[i] = outline(xy, np.asarray(self.original.faces))[0]
            losses.append(silhouette_loss(v @ frame, self.faces, self.targets[i]))
        return torch.stack(losses).mean()
