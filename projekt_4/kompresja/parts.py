"""Source-only, face-budgeted vertex removal. No reference meshes or learned weights.

We keep one original endpoint of each selected edge. Removal costs measure absolute
swept volumes, boundary displacement and the rotation of the surviving triangles.
Only non-neighboring vertices are removed together in a batch.
"""

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def clean(v, f):
    """Deduplicate including reversed copies, collapse zero-area faces, keep winding."""
    i, j, k = np.sort(f, axis=1).T
    ids = np.unique((i * len(v) + j) * len(v) + k, return_index=True)[1]
    ids = ids[(i[ids] != j[ids]) & (j[ids] != k[ids])]
    f = f[np.sort(ids)]
    a, b, c = f.T
    normal = np.cross(v[b] - v[a], v[c] - v[a])
    return f[dot(normal, normal) > 1e-22]


def edges(f, n):
    x, y, z = f.T
    a, b = np.r_[x, y, z], np.r_[y, z, x]
    ids, first, count = np.unique(
        np.minimum(a, b) * n + np.maximum(a, b), return_counts=True, return_index=True
    )
    return ids // n, ids % n, first % len(f), count


def components(v, f):
    a, b, c = f.T
    graph = coo_matrix((np.ones(2 * len(f)), (np.r_[a, b], np.r_[b, c])), shape=(len(v),) * 2)
    n, id = connected_components(graph, directed=False)
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, id, v)
    np.maximum.at(hi, id, v)
    return id, (hi - lo).max(axis=1)


def candidate(v, f, protection):
    """Rank directed edge contractions; each star is evaluated before and after the move."""
    n = len(v)
    i, j, ix, degree = edges(f, n)
    start, end = np.r_[i, j], np.r_[j, i]
    move = v[end] - v[start]
    length = np.sqrt(dot(move, move))
    a, b, c = f.T
    normals = np.cross(v[b] - v[a], v[c] - v[a])
    area = np.sqrt(dot(normals, normals))
    # Add a virtual side wall to each open edge so planar boundaries also have a cost.
    open_ = degree == 1
    u, w = i[open_], j[open_]
    wall = np.cross(v[w] - v[u], normals[ix[open_]] / area[ix[open_], None])
    wall = wall * np.sqrt(area[ix[open_]])[:, None]
    normals = np.concatenate((normals, wall))
    centers = np.r_[a, b, c, u, w]
    ids = np.r_[np.tile(np.arange(len(f)), 3), np.tile(np.arange(len(u)) + len(f), 2)]
    opposite = np.r_[b, c, a, w, u]
    other = np.r_[c, a, b, w, u]
    counts = np.bincount(centers, minlength=n)
    offsets = counts.cumsum() - counts
    reps = counts[start]
    choice = np.repeat(np.arange(len(start)), reps)
    order = np.argsort(centers, kind="stable")
    row = order[np.arange(len(choice)) + np.repeat(offsets[start] - (reps.cumsum() - reps), reps)]
    ns = normals[ids[row]]
    cost = np.bincount(choice, weights=np.abs(dot(ns, move[choice])), minlength=len(start))
    # A collapse costs extra if it folds or swings a surviving face.
    p, q = opposite[row], other[row]
    keep = (p != q) & (p != end[choice]) & (q != end[choice])
    ci, fr = choice[keep], ids[row[keep]]
    before = normals[fr]
    after = before + np.cross(move[ci], v[p[keep]] - v[q[keep]])
    cosine = dot(before, after) / (area[fr] * np.sqrt(dot(after, after)).clip(1e-22))
    bend = np.bincount(ci, weights=area[fr] * np.maximum(0.4 - cosine, 0), minlength=len(start))
    # For highly non-manifold input, many flat overlapping triangles produce
    # zero swept volume. Penalize long jumps in such neighborhoods more heavily.
    weight = 1.0 if np.mean(degree >= 3) > 0.15 else 0.005
    cost += length * (4 * bend + weight * length**2)
    if protection is not None:
        part, extent = protection
        owner = part[start]
        size = np.bincount(part[f[:, 0]], minlength=len(extent))[owner]
        # Protect components with large spatial extent but few remaining triangles.
        cost += 0.012 * extent[owner] ** 3 / (size / 8) ** 3
    # Select one orientation of each edge, then one minimum per neighborhood.
    m = len(i)
    order = np.argsort(np.minimum(cost[:m], cost[m:]), kind="stable")
    choices = order + (cost[m:][order] < cost[:m][order]) * m
    rank = np.full(n, m)
    np.minimum.at(rank, start[choices], np.arange(m))
    local = rank.copy()
    np.minimum.at(local, i, rank[j])
    np.minimum.at(local, j, rank[i])
    take = local[start[choices]] == np.arange(m)
    # A local minimum may still cost much more than points in a different component.
    take[max(1, m // 8) :] = False
    return start[choices], end[choices], degree[order], take


def slender(v, f, protection, budget):
    """Use a few source corners for slender members if 12 triangles per part won't fit."""
    part, extent = protection
    count = np.bincount(part[f[:, 0]], minlength=len(extent))
    if budget > 12 * np.count_nonzero(count):
        return f, np.empty((0, 3), dtype=int)
    keep = np.zeros(len(count), dtype=bool)
    proxies = []
    # Restrict the replacement to long components spanning a substantial fraction of the mesh.
    for j in np.flatnonzero((count >= 12) & (extent > 0.4 * np.ptp(v, axis=0).max())):
        ids = np.flatnonzero(part == j)
        pts = v[ids]
        d = np.ptp(pts, axis=0)
        axis = np.argmax(d)
        aspect = d[axis] / max(1e-10, np.sort(d)[-2])
        if aspect < 7:
            continue
        p = pts[:, axis]
        cross = np.delete(pts, axis, axis=1)
        ends = []
        for x in [p.min(), p.max()]:
            selected = np.flatnonzero(np.abs(p - x) < 0.002 * d[axis])
            uv = cross[selected]
            order = ((uv - uv.mean(0)) @ np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T).argmax(0)
            if len(set(order)) == 4:
                ends.append(ids[selected[order]])
        if len(ends) != 2:
            continue
        ids8 = np.concatenate(ends)
        if aspect >= 20:
            # A folded open L-profile costs four triangles per slender bar.
            proxy = ids8[np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5]])]
            if axis == 1:
                proxy = proxy[:, ::-1]
        else:
            proxy = ids8[
                np.array(
                    [
                        [0, 2, 1],
                        [0, 3, 2],
                        [4, 5, 6],
                        [4, 6, 7],
                        [0, 1, 5],
                        [0, 5, 4],
                        [1, 2, 6],
                        [1, 6, 5],
                        [2, 3, 7],
                        [2, 7, 6],
                        [3, 0, 4],
                        [3, 4, 7],
                    ]
                )
            ]
            if axis == 1:
                proxy = proxy[:, ::-1]
        keep[j] = True
        proxies.append(proxy)
    if not proxies or sum(map(len, proxies)) > 0.55 * budget or np.all(keep[count > 0]):
        return f, np.empty((0, 3), dtype=int)
    return f[~keep[part[f[:, 0]]]], np.concatenate(proxies)


def simplify(original, target_faces: int, protect=True):
    """Simplify a normalized Trimesh to approximately the specified triangle budget."""
    v = np.asarray(original.vertices)
    f = clean(v, np.asarray(original.faces))
    budget = max(4, int(target_faces))
    protection = components(v, f) if protect else None
    if protect:
        f, locked = slender(v, f, protection, budget)
        budget -= len(locked)
    while len(f) > budget:
        need = len(f) - budget
        start, end, drop, independent = candidate(v, f, protection)
        selected = np.flatnonzero(independent & (drop <= need))
        selected = selected[drop[selected].cumsum() <= need]
        if not len(selected):
            valid = np.flatnonzero(drop <= need)
            selected = valid[:1] if len(valid) else np.array([drop.argmin()])
        while True:
            redirect = np.arange(len(v))
            redirect[start[selected]] = end[selected]
            nxt = clean(v, redirect[f])
            if len(nxt) >= budget or len(selected) == 1:
                break
            selected = selected[: -max(1, (budget - len(nxt)) // 2)]
            if not len(selected):
                selected = np.array([0])
        if len(nxt) < budget:
            # At the end, prefer an exact-budget alternative when one is available.
            for s, t in zip(start[drop <= need][:24], end[drop <= need][:24]):
                trial = clean(v, np.where(f == s, t, f))
                if len(trial) >= budget:
                    nxt = trial
                    break
        if not len(nxt) or len(nxt) >= len(f):
            break
        f = nxt
    if protect:
        f = np.vstack((f, locked))
    active, inv = np.unique(f.ravel(), return_inverse=True)
    return trimesh.Trimesh(v[active], inv.reshape(-1, 3), process=False)
