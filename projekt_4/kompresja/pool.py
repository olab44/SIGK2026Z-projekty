"""Form a hierarchy of pooled graphs from the normalized source, independently of QEM."""

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def counts(mesh):
    return np.array([len(mesh.vertices), len(mesh.edges_unique), len(mesh.faces)])


def cluster(source, width, offset):
    cells = np.floor(np.asarray(source.vertices) / width + offset).astype(np.int32)
    inverse = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    sizes = np.bincount(inverse)
    vertices = np.column_stack([np.bincount(inverse, weights=x) / sizes for x in source.vertices.T])
    faces = inverse[source.faces]
    a, b, c = faces.T
    valid = (a != b) & (b != c) & (c != a)
    if valid.sum() < 4:
        return None
    mesh = trimesh.Trimesh(vertices, faces[valid], process=False)
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh if len(mesh.faces) >= 4 else None


# Fixed pre-test policies. Small meshes need enough sites for disconnected parts.
PROFILES = {"small": (0.18, 60, 400), "detail": (0.37, 120, 800)}


def pool(original):
    n = counts(original)
    caps = {
        k: min(int(n[0] * 0.72), max(floor, min(cap, round(n[0] * rate))))
        for k, (rate, floor, cap) in PROFILES.items()
    }
    source = original.copy()
    source.merge_vertices()
    source.update_faces(source.unique_faces())
    source.update_faces(source.nondegenerate_faces())
    source.remove_unreferenced_vertices()
    ref = trimesh.sample.sample_surface(original, 3200, seed=93)[0]
    tree = cKDTree(ref)
    best = {}
    for resolution in np.geomspace(2, 180, 39):
        for offset in (0.5, 0.0):
            mesh = cluster(source, 2 / resolution, offset)
            if (
                mesh is None
                or len(mesh.vertices) > max(caps.values())
                or not (counts(mesh) < n).all()
            ):
                continue
            pts = trimesh.sample.sample_surface(mesh, 3200, seed=94)[0]
            a = tree.query(pts)[0]
            b = cKDTree(pts).query(ref)[0]
            dist = a.mean() + b.mean() + 0.25 * (np.quantile(a, 0.95) + np.quantile(b, 0.95))
            for key, cap in caps.items():
                if len(mesh.vertices) <= cap and (key not in best or dist < best[key][0]):
                    best[key] = (dist, mesh)
    if set(best) != set(caps):
        raise ValueError(f"No reduced mesh for source with {n.tolist()} vertices, edges and faces")
    return {k: pair[1] for k, pair in best.items()}


def features(original, mesh, seed=100, n=12000):
    """Pool bidirectional surface discrepancies at the sites of the coarse graph."""
    import torch

    src = trimesh.sample.sample_surface(original, n, seed=seed)[0]
    pts, fi, bary = trimesh.sample.sample_surface(mesh, n, seed=seed + 1, return_barycentric=True)
    near_src = cKDTree(src).query(pts)[1]
    near_pts = cKDTree(pts).query(src)[1]
    nv = len(mesh.vertices)
    spacing = np.sqrt(mesh.area / n)
    vec, stats, mass = [], [], []
    for take, dest in [(np.arange(n), src[near_src]), (near_pts, src)]:
        diff = dest - pts[take]
        ids = np.asarray(mesh.faces)[fi[take]].ravel()
        w = bary[take].ravel()
        total = np.bincount(ids, weights=w, minlength=nv)

        def avg(x, ids=ids, w=w, total=total):
            return np.bincount(ids, weights=w * np.repeat(x, 3), minlength=nv) / total.clip(
                min=1e-8
            )

        move = np.column_stack([avg(axis) for axis in diff.T])
        mag = np.linalg.norm(move, axis=1)
        spread = avg(np.linalg.norm(diff, axis=1))
        stats.extend(
            [
                np.log1p(total),
                np.log1p(mag / spacing),
                np.log1p(spread / spacing),
                mag / (spread + 1e-8),
            ]
        )
        mass.append(total)
        vec.append(move)
    stats.append((mass[0] - mass[1]) / (mass[0] + mass[1] + 1e-8))
    stats.append(
        (vec[0] * vec[1]).sum(1)
        / (np.linalg.norm(vec[0], axis=1) * np.linalg.norm(vec[1], axis=1) + 1e-8)
    )
    return (
        torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32),
        torch.tensor(np.column_stack(stats), dtype=torch.float32),
        torch.tensor(np.stack(vec, axis=1), dtype=torch.float32),
    )
